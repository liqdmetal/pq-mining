@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" > build\mq\vcvars.log 2>&1
if errorlevel 1 (
    echo VCVARS_FAILED >> build\mq\build_result.log
    exit /b 1
)
if not exist build\mq mkdir build\mq
cl /O2 /arch:AVX2 cuda\mq_fes.c /Febuild\mq\mq_fes_msvc.exe > build\mq\cl.log 2>&1
if errorlevel 1 (
    echo CL_FAILED >> build\mq\build_result.log
    exit /b 1
)
echo BUILD_OK >> build\mq\build_result.log
build\mq\mq_fes_msvc.exe --self-test >> build\mq\build_result.log 2>&1
