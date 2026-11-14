@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    echo ERROR: vcvars64 failed
    exit /b 1
)
if not exist build\mq mkdir build\mq
cd /d "%~dp0"
cl /O2 /arch:AVX2 cuda\mq_fes.c /Febuild\mq\mq_fes_msvc.exe
if errorlevel 1 (
    echo BUILD FAILED
    exit /b 1
)
echo BUILD SUCCESS
build\mq\mq_fes_msvc.exe --self-test
