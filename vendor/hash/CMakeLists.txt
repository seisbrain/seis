# HASH v1.2 (Hardebeck & Shearer), built for seis.
set(HASH_SUBS
  fmech_subs.f fmamp_subs.f pol_subs.f uncert_subs.f util_subs.f vel_subs.f)

add_library(hash_subs OBJECT ${HASH_SUBS})
target_compile_options(hash_subs PRIVATE ${SEIS_LEGACY_FFLAGS})

add_executable(hash_seis seis_driver.f $<TARGET_OBJECTS:hash_subs>)
target_compile_options(hash_seis PRIVATE ${SEIS_LEGACY_FFLAGS})
target_link_options(hash_seis PRIVATE ${SEIS_STATIC_LINK_FLAGS})

seis_install_programs(hash_seis)
