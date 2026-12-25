Option Explicit

Dim fso, shell, repoDir, pythonw, envPython, candidate, execObj, line, cmd, i, arg
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

repoDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = ""

envPython = shell.ExpandEnvironmentStrings("%KNEE_SERVER_PYTHON%")
If envPython <> "" And envPython <> "%KNEE_SERVER_PYTHON%" Then
    candidate = Replace(envPython, "python.exe", "pythonw.exe", 1, -1, vbTextCompare)
    If fso.FileExists(candidate) Then
        pythonw = candidate
    End If
End If

If pythonw = "" And fso.FileExists("D:\Anaconda\envs\myenv\pythonw.exe") Then
    pythonw = "D:\Anaconda\envs\myenv\pythonw.exe"
End If

If pythonw = "" And fso.FileExists("D:\Anaconda\envs\knee_ui\pythonw.exe") Then
    pythonw = "D:\Anaconda\envs\knee_ui\pythonw.exe"
End If

If pythonw = "" Then
    On Error Resume Next
    Set execObj = shell.Exec("where pythonw.exe")
    If Err.Number = 0 Then
        Do While Not execObj.StdOut.AtEndOfStream
            line = Trim(execObj.StdOut.ReadLine())
            If line <> "" And fso.FileExists(line) Then
                pythonw = line
                Exit Do
            End If
        Loop
    End If
    On Error GoTo 0
End If

If pythonw = "" Then
    MsgBox "pythonw.exe was not found." & vbCrLf & vbCrLf & _
           "Please verify D:\Anaconda\envs\myenv or D:\Anaconda\envs\knee_ui is installed, " & _
           "or run Start_BoneAnchor.bat to inspect detailed output.", _
           vbCritical, "BoneAnchor"
    WScript.Quit 1
End If

shell.CurrentDirectory = repoDir
cmd = """" & pythonw & """ """ & repoDir & "\app\start_studio.py"" --gui-errors"
For i = 0 To WScript.Arguments.Count - 1
    arg = WScript.Arguments(i)
    cmd = cmd & " """ & Replace(arg, """", """""") & """"
Next
shell.Run cmd, 0, False
