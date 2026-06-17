Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
appDir = fso.GetParentFolderName(WScript.ScriptFullName)
launcher = appDir & "\launch_wangcai.py"

venvPyw = appDir & "\.venv\Scripts\pythonw.exe"

If fso.FileExists(venvPyw) Then
    cmd = """" & venvPyw & """ """ & launcher & """"
Else
    cmd = "pyw -3.12 """ & launcher & """"
End If

shell.Run cmd, 0, False
