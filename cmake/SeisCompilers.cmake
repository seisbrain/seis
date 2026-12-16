# Shared compiler settings for the legacy Fortran and C programs.
include(CheckFortranCompilerFlag)
include(CheckLinkerFlag)

# Flags that let old Fortran 77 code compile with current gfortran.
set(SEIS_LEGACY_FFLAGS "")
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  list(APPEND SEIS_LEGACY_FFLAGS -std=legacy)
  check_fortran_compiler_flag(-fallow-argument-mismatch SEIS_HAS_ARG_MISMATCH)
  if(SEIS_HAS_ARG_MISMATCH)
    list(APPEND SEIS_LEGACY_FFLAGS -fallow-argument-mismatch)
  endif()
endif()

# Link the Fortran and C runtimes statically where possible so the programs
# run without a compiler installed. auditwheel/delocate bundle anything left.
set(SEIS_STATIC_LINK_FLAGS "")
if(NOT APPLE)
  foreach(flag -static-libgfortran -static-libquadmath -static-libgcc)
    string(MAKE_C_IDENTIFIER "SEIS_HAS${flag}" var)
    check_linker_flag(Fortran "${flag}" ${var})
    if(${var})
      list(APPEND SEIS_STATIC_LINK_FLAGS ${flag})
    endif()
  endforeach()
endif()

# seis_program(<target>) installs a program into the package.
function(seis_install_programs)
  install(TARGETS ${ARGN} RUNTIME DESTINATION ${SEIS_BIN_DIR})
endfunction()
