@echo off
call "E:\Tools\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
python -X utf8 order.py || exit /b 1
for %%i in (r512) do "E:\Tools\dev\ninja\ninja.exe" -C F:\strata-r5-lp-build -f %%i.ninja -j 4 %%i.exe > %%i.build.log 2>&1
