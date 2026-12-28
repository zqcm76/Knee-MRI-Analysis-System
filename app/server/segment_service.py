import gc
import os
from pathlib import Path
from .timing import timed
from .seg_profile import profile_prediction


def _release_cuda_cache() -> None:
    """Force GC and release unused CUDA allocator blocks when available."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

class NNUNetPredictorService:
    def __init__(self, model_folder):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        self.model_folder = model_folder
        for relative in ("dataset.json", "plans.json", "fold_all/checkpoint_final.pth"):
            if not (self.model_folder / relative).is_file():
                raise FileNotFoundError(f"缺少 nnU-Net 模型文件：{self.model_folder / relative}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"加载模型：{self.model_folder}；设备：{self.device}", flush=True)
        self.predictor = nnUNetPredictor(
            tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
            perform_everything_on_device=self.device.type == "cuda",
            device=self.device, verbose=False,
        )
        self.predictor.initialize_from_trained_model_folder(
            str(self.model_folder), use_folds=("all",), checkpoint_name="checkpoint_final.pth"
        )
        print("模型加载完成", flush=True)

    def predict_probabilities(self, raw):
        results = self.predictor.predict_from_files_sequential(
            [[str(raw)]], None, save_probabilities=True, overwrite=True
        )
        return results[0][1]

    def predict_from_files(self, input_paths, output_folder, probabilities=False):
        output = Path(output_folder)
        output.mkdir(parents=True, exist_ok=True)
        expected = []
        for channels in input_paths:
            if not channels:
                raise ValueError("输入病例没有影像文件")
            for path in channels:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
            name = Path(channels[0]).name
            if not name.endswith("_0000.nii.gz"):
                raise ValueError("首通道文件名必须以 _0000.nii.gz 结尾")
            expected.append(output / (name[:-12] + ".nii.gz"))
        self.predictor.predict_from_files_sequential(
            input_paths, str(output), save_probabilities=probabilities, overwrite=True,
        )
        for path in expected:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"未生成分割结果：{path}")
        return [str(path) for path in expected]



class ModelCache:
    """One cache per FastAPI lifespan. The single task worker serializes calls."""
    def __init__(self):
        self.models = {}

    def clear(self):
        self.models.clear()
        _release_cuda_cache()

    def predict(self, raw, folders, work, log_path):
        def log(message):
            line = f"[seg pid={os.getpid()}] {message}"
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as stream:
                print(line, file=stream)

        ensemble = len(folders) > 1
        memory = ensemble and os.getenv("KNEE_MEMORY_ENSEMBLE", "1") == "1"
        keep_loaded = os.getenv("KNEE_KEEP_MODELS_LOADED", "1") == "1"
        average = None
        first = None
        inputs = []
        for cfg, folder in folders.items():
            key = (cfg, folder)
            if key not in self.models:
                log(f"load {cfg}")
                with timed(f"seg.{cfg}.load", log_path):
                    self.models[key] = NNUNetPredictorService(folder)
            else:
                log(f"reuse {cfg}")
            model = self.models[key]
            output = work / cfg
            try:
                with profile_prediction(cfg, log_path), timed(f"seg.{cfg}.predict", log_path):
                    if memory:
                        probs = model.predict_probabilities(raw)
                    else:
                        model.predict_from_files([[str(raw)]], output, probabilities=ensemble)
                device = next(model.predictor.network.parameters()).device
                log(f"{cfg} weights={device}")
            except Exception:
                self.models.pop(key, None)
                del model
                _release_cuda_cache()
                raise
            if first is None:
                first = model.predictor
            if memory:
                with timed(f"seg.{cfg}.accumulate", log_path):
                    if average is None:
                        average = probs.astype("float32", copy=False)
                    else:
                        if (probs.shape != average.shape or
                                first.dataset_json["labels"] != model.predictor.dataset_json["labels"]):
                            raise ValueError("Ensemble shape or label mismatch")
                        average += probs
                    del probs
            elif ensemble:
                inputs.append(str(output / "image.npz"))
            if not keep_loaded:
                self.models.pop(key, None)
                del model
                _release_cuda_cache()
        if memory:
            output = work / "merged"
            output.mkdir()
            target = output / "image.nii.gz"
            with timed("seg.ensemble.finalize_write", log_path):
                average /= len(folders)
                labels = first.label_manager.convert_probabilities_to_segmentation(average)
                del average
                reader = first.plans_manager.image_reader_writer_class()
                image, properties = reader.read_images([str(raw)])
                if labels.shape != image.shape[1:]:
                    raise ValueError("Ensemble and input grid size mismatch")
                del image
                reader.write_seg(labels, str(target), properties)
            _release_cuda_cache()
            return target
        if ensemble:
            from nnunetv2.ensembling.ensemble import merge_files
            output = work / "merged"
            log("ensemble 2d + 3d_fullres")
            output.mkdir()
            with timed("seg.ensemble.merge", log_path):
                merge_files(inputs, str(output / "image"), ".nii.gz",
                            first.plans_manager.image_reader_writer_class(),
                            first.label_manager)
        _release_cuda_cache()
        return output / "image.nii.gz"
