@echo off
call "E:\Tools\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "ROCM_ROOT=E:/Strata-0225/.rocm-win/Lib/site-packages/_rocm_sdk_devel"
"E:\Tools\dev\cmake\bin\cmake.exe" -S "E:\Strata-leap-upstream\engine" -B "E:\Strata-leap-upstream\build-fn-iq3s" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MAKE_PROGRAM="E:/Tools/dev/ninja/ninja.exe" ^
  -DCMAKE_C_COMPILER="%ROCM_ROOT%/lib/llvm/bin/clang.exe" ^
  -DCMAKE_CXX_COMPILER="%ROCM_ROOT%/lib/llvm/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%ROCM_ROOT%/lib/llvm/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="%ROCM_ROOT%" ^
  -DCMAKE_PREFIX_PATH="%ROCM_ROOT%" ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 ^
  -DCMAKE_HIP_FLAGS="--rocm-path=%ROCM_ROOT% --rocm-device-lib-path=%ROCM_ROOT%/lib/llvm/amdgcn/bitcode" ^
  -DSTRATA_ENABLE_CUDA=OFF ^
  -DSTRATA_ENABLE_HIP=ON ^
  -DSTRATA_ENABLE_SYCL=OFF ^
  -DSTRATA_GEOMETRY=flash_next ^
  -DSTRATA_PORTABLE=ON ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_Q6K_EXPERTS=ON ^
  -DSTRATA_OWN_CPU_QUANT=ON ^
  -DSTRATA_AMD_COMMUNITY_TUNING=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_BUILD_SPLIT=OFF
if errorlevel 1 exit /b %errorlevel%
"E:\Tools\dev\cmake\bin\cmake.exe" --build "E:\Strata-leap-upstream\build-fn-iq3s" --target strata -j 12
exit /b %errorlevel%
