# REAL (Rapid Earthquake Association and Location; Miao Zhang, MIT), built
# for seis's differential tests. Compiled with OpenMP as the original
# Makefile does, at -O2 instead of -Os and without floating-point
# contraction, so that its arithmetic is plain IEEE double on every target
# (x86-64 emits no FMA without -march; aarch64 would contract).
find_package(OpenMP COMPONENTS C)
add_executable(REAL ${CMAKE_CURRENT_SOURCE_DIR}/src/REAL/REAL.c)
target_compile_options(REAL PRIVATE -w
  $<$<C_COMPILER_ID:GNU,Clang>:-std=gnu17 -ffp-contract=off>)
target_link_libraries(REAL PRIVATE m)
if(OpenMP_C_FOUND)
  target_link_libraries(REAL PRIVATE OpenMP::OpenMP_C)
endif()
target_link_options(REAL PRIVATE ${SEIS_STATIC_LINK_FLAGS})
seis_install_programs(REAL)
