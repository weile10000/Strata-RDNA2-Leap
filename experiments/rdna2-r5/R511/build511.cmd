@echo off
call "E:\Tools\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
python -X utf8 build511.py || exit /b 1
python -X utf8 width511.py || exit /b 1
for %%i in (r511 r511a r511w) do "E:\Tools\dev\ninja\ninja.exe" -C F:\strata-r5-lp-build -f %%i.ninja -j 4 %%i.exe > %%i.build.log 2>&1 || exit /b 1
