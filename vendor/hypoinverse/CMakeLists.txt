# Hypoinverse 1.41 (Fred Klein, USGS), built for aseis.
set(HYP_SOURCES
  hyp.for hybda.for hycmd.for hysta.for hydel.for hyate.for hyfmc.for
  hycal.for hyxmc.for hycrh.for hycrt.for hystl.for hyopen.for hyinit.for
  hyphs.for hysou.for hytrl.for hyloc.for hysol.for hysvd.f hytra.for
  hytrh.for hytrt.for hymag.for hyrep.for hylst.for hysum.for hyinp.for
  hypro.for medwt.for utmcal.for hydelt.f hyedit.f hytime.f hybeg.f
  hypref.for hymagp.for linv.for linvol.for hyfile.for hylinv.for
  hylin.for hycre.for hytre.for trvcon.for hydatum.for allsubs.f)
list(TRANSFORM HYP_SOURCES PREPEND source/)

add_executable(hyp2000 ${HYP_SOURCES})
target_include_directories(hyp2000 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/source)
target_compile_options(hyp2000 PRIVATE ${ASEIS_LEGACY_FFLAGS})
target_link_options(hyp2000 PRIVATE ${ASEIS_STATIC_LINK_FLAGS})

aseis_install_programs(hyp2000)
