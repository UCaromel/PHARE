cmake_minimum_required (VERSION 3.20.1)

project(test-mhd-hybrid-messenger)

set(SOURCES_CPP
  test_mhd_hybrid.cpp
   )

add_executable(${PROJECT_NAME} ${SOURCES_CPP})

add_dependencies(${PROJECT_NAME} cpp_etc)

target_include_directories(${PROJECT_NAME} PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  ${GTEST_INCLUDE_DIRS}
  )

target_link_libraries(${PROJECT_NAME} PRIVATE
  phare_simulator
  pybind11::embed
  ${GTEST_LIBS}
)


add_no_mpi_phare_test(${PROJECT_NAME} ${CMAKE_CURRENT_BINARY_DIR})

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job.py ${CMAKE_CURRENT_BINARY_DIR}/job.py @ONLY)


# MHD on level 0, hybrid on levels 1 and 2, one test per interpolation order
foreach(interp 1 2 3)
  set(name test-mhd-hybrid-three-levels-interp${interp})
  add_executable(${name} test_mhd_hybrid_three_levels.cpp)
  add_dependencies(${name} cpp_etc)
  target_compile_definitions(${name} PRIVATE PHARE_TEST_INTERP=${interp}
                                             PHARE_TEST_JOB="job_three_levels_interp${interp}")
  target_include_directories(${name} PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    ${GTEST_INCLUDE_DIRS}
    )
  target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
  add_no_mpi_phare_test(${name} ${CMAKE_CURRENT_BINARY_DIR})
  set(INTERP ${interp})
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_three_levels.py.in
                 ${CMAKE_CURRENT_BINARY_DIR}/job_three_levels_interp${interp}.py @ONLY)

  # the tests of the three levels that hold with two
  set(name test-mhd-hybrid-two-levels-interp${interp})
  add_executable(${name} test_mhd_hybrid_three_levels.cpp)
  add_dependencies(${name} cpp_etc)
  target_compile_definitions(${name} PRIVATE PHARE_TEST_INTERP=${interp} PHARE_TEST_TWO_LEVELS
                                             PHARE_TEST_JOB="job_two_levels_interp${interp}")
  target_include_directories(${name} PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    ${GTEST_INCLUDE_DIRS}
    )
  target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
  add_no_mpi_phare_test(${name} ${CMAKE_CURRENT_BINARY_DIR})
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_two_levels.py.in
                 ${CMAKE_CURRENT_BINARY_DIR}/job_two_levels_interp${interp}.py @ONLY)
endforeach()


# the same levels with a refinement limiter and a state with jumps
set(name test-mhd-hybrid-three-levels-limiter)
add_executable(${name} test_mhd_hybrid_three_levels.cpp)
add_dependencies(${name} cpp_etc)
target_compile_definitions(${name} PRIVATE PHARE_TEST_INTERP=1 PHARE_TEST_LIMITER
                                           PHARE_TEST_JOB="job_three_levels_limiter")
target_include_directories(${name} PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  ${GTEST_INCLUDE_DIRS}
  )
target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
add_no_mpi_phare_test(${name} ${CMAKE_CURRENT_BINARY_DIR})
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_three_levels_limiter.py
               ${CMAKE_CURRENT_BINARY_DIR}/job_three_levels_limiter.py @ONLY)


# the total energy of the first hybrid level rebuilt from the refined ion pressure
set(name test-ion-pressure-refine)
add_executable(${name} test_ion_pressure_refine.cpp)
add_dependencies(${name} cpp_etc)
target_include_directories(${name} PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  ${GTEST_INCLUDE_DIRS}
  )
target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
add_no_mpi_phare_test(${name} ${CMAKE_CURRENT_BINARY_DIR})


# the electrons of a uniform state in the pressure of the MHD level, or apart in its energy
macro(configure_electron_jobs job)
  set(MHD_TE 0.0)
  set(PRESSURE 1.2)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${job}.py.in ${CMAKE_CURRENT_BINARY_DIR}/${job}.py
                 @ONLY)
  set(MHD_TE 0.2)
  set(PRESSURE 1.0)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${job}.py.in
                 ${CMAKE_CURRENT_BINARY_DIR}/${job}_electrons.py @ONLY)
endmacro()


# what the hybrid level hands back to the MHD level: one job per test, the Python job being
# read once per process
configure_electron_jobs(job_return_uniform)
foreach(name fluxes fluxes_electrons reflux external_field)
  set(source test_mhd_hybrid_${name}.cpp)
  if(name STREQUAL "fluxes")
    set(job job_return_uniform)
  elseif(name STREQUAL "fluxes_electrons")
    set(job job_return_uniform_electrons)
    set(source test_mhd_hybrid_fluxes.cpp)
  elseif(name STREQUAL "reflux")
    set(job job_return_steps)
  else()
    set(job job_external_field)
  endif()
  string(REPLACE "_" "-" suffix ${name})
  set(target test-mhd-hybrid-${suffix})
  add_executable(${target} ${source})
  add_dependencies(${target} cpp_etc)
  target_compile_definitions(${target} PRIVATE PHARE_TEST_JOB="${job}")
  if(name STREQUAL "fluxes_electrons")
    target_compile_definitions(${target} PRIVATE PHARE_TEST_MHD_TE=0.2)
  endif()
  target_include_directories(${target} PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    ${GTEST_INCLUDE_DIRS}
    )
  target_link_libraries(${target} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
  add_no_mpi_phare_test(${target} ${CMAKE_CURRENT_BINARY_DIR})
  if(NOT name MATCHES "^fluxes")
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${job}.py ${CMAKE_CURRENT_BINARY_DIR}/${job}.py @ONLY)
  endif()
endforeach()


# the fluxes handed back from the particles crossing the border of level 1: the composite mass
# for each interpolation order, with two and three levels, one test per case of the job
# (PHARE_TEST_CASE); the crossing fluxes of a drifting Maxwellian
foreach(interp 1 2 3)
  foreach(levels 2 3)
    set(name test-mhd-hybrid-crossings-interp${interp}-levels${levels})
    set(job job_crossings_interp${interp}_levels${levels})
    add_executable(${name} test_mhd_hybrid_crossings.cpp)
    add_dependencies(${name} cpp_etc)
    target_compile_definitions(${name} PRIVATE PHARE_TEST_INTERP=${interp} PHARE_TEST_JOB="${job}")
    target_include_directories(${name} PRIVATE
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
      ${GTEST_INCLUDE_DIRS}
      )
    target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
    set(INTERP ${interp})
    set(LEVELS ${levels})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_crossings.py.in
                   ${CMAKE_CURRENT_BINARY_DIR}/${job}.py @ONLY)
    if(${PHARE_EXEC_LEVEL_MIN} GREATER ${PHARE_UNLEVELED_TEST_LEVEL}
       OR (testMPI AND NOT forceSerialTests))
      skip_building(${name})
      continue()
    endif()
    add_phare_test_build_flags_(${name})
    foreach(case drift jump converge)
      add_test(NAME ${name}-${case}
               COMMAND sh ${PHARE_PROJECT_DIR}/res/cmake/gtest_output.sh ./${name}
               WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
      set_exe_paths_(${name}-${case})
      set_property(TEST ${name}-${case} APPEND PROPERTY ENVIRONMENT PHARE_TEST_CASE=${case})
      # one gtest report per binary: its cases one after the other
      set_property(TEST ${name}-${case} PROPERTY RESOURCE_LOCK ${name})
    endforeach()
  endforeach()
endforeach()

configure_electron_jobs(job_crossings_drift)
foreach(electrons "" "-electrons")
  set(name test-mhd-hybrid-crossings-fluxes${electrons})
  string(REPLACE "-" "_" suffix "${electrons}")
  add_executable(${name} test_mhd_hybrid_crossings.cpp)
  add_dependencies(${name} cpp_etc)
  target_compile_definitions(${name} PRIVATE PHARE_TEST_FLUXES
                                             PHARE_TEST_JOB="job_crossings_drift${suffix}")
  if(electrons)
    target_compile_definitions(${name} PRIVATE PHARE_TEST_MHD_TE=0.2)
  endif()
  target_include_directories(${name} PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    ${GTEST_INCLUDE_DIRS}
    )
  target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
  add_no_mpi_phare_test(${name} ${CMAKE_CURRENT_BINARY_DIR})
endforeach()


# physical faces of the MHD level around the hybrid level: what enters the box through them
set(name test-mhd-hybrid-faces)
add_executable(${name} test_mhd_hybrid_faces.cpp)
add_dependencies(${name} cpp_etc)
target_include_directories(${name} PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  ${GTEST_INCLUDE_DIRS}
  )
target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_faces.py ${CMAKE_CURRENT_BINARY_DIR}/job_faces.py
               @ONLY)
if(${PHARE_EXEC_LEVEL_MIN} GREATER ${PHARE_UNLEVELED_TEST_LEVEL}
   OR (testMPI AND NOT forceSerialTests))
  skip_building(${name})
else()
  add_phare_test_build_flags_(${name})
  foreach(case periodic_y open_y)
    add_test(NAME ${name}-${case}
             COMMAND sh ${PHARE_PROJECT_DIR}/res/cmake/gtest_output.sh ./${name}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_exe_paths_(${name}-${case})
    set_property(TEST ${name}-${case} APPEND PROPERTY ENVIRONMENT PHARE_TEST_CASE=${case})
    set_property(TEST ${name}-${case} PROPERTY RESOURCE_LOCK ${name})
  endforeach()
endif()


# the border face each ion crossing the border of level 1 beside a line between two patches is
# counted on: level 1 a square, or with a concave corner (PHARE_TEST_CASE)
foreach(interp 1 3)
  set(name test-mhd-hybrid-border-faces-interp${interp})
  set(job job_border_faces_interp${interp})
  add_executable(${name} test_mhd_hybrid_border_faces.cpp)
  add_dependencies(${name} cpp_etc)
  target_compile_definitions(${name} PRIVATE PHARE_TEST_INTERP=${interp} PHARE_TEST_JOB="${job}")
  target_include_directories(${name} PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
    ${GTEST_INCLUDE_DIRS}
    )
  target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
  set(INTERP ${interp})
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_border_faces.py.in
                 ${CMAKE_CURRENT_BINARY_DIR}/${job}.py @ONLY)
  if(${PHARE_EXEC_LEVEL_MIN} GREATER ${PHARE_UNLEVELED_TEST_LEVEL}
     OR (testMPI AND NOT forceSerialTests))
    skip_building(${name})
    continue()
  endif()
  add_phare_test_build_flags_(${name})
  foreach(case box corner box_electrons corner_electrons)
    add_test(NAME ${name}-${case}
             COMMAND sh ${PHARE_PROJECT_DIR}/res/cmake/gtest_output.sh ./${name}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_exe_paths_(${name}-${case})
    set_property(TEST ${name}-${case} APPEND PROPERTY ENVIRONMENT PHARE_TEST_CASE=${case})
    set_property(TEST ${name}-${case} PROPERTY RESOURCE_LOCK ${name})
  endforeach()
endforeach()


# the level ghost particles of patches on either side of a periodic border, along one direction or
# two (PHARE_TEST_CASE)
set(name test-mhd-hybrid-periodic-ghosts)
add_executable(${name} test_mhd_hybrid_periodic_ghosts.cpp)
add_dependencies(${name} cpp_etc)
target_include_directories(${name} PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  ${GTEST_INCLUDE_DIRS}
  )
target_link_libraries(${name} PRIVATE phare_simulator pybind11::embed ${GTEST_LIBS})
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/job_periodic_ghosts.py
               ${CMAKE_CURRENT_BINARY_DIR}/job_periodic_ghosts.py @ONLY)
if(${PHARE_EXEC_LEVEL_MIN} GREATER ${PHARE_UNLEVELED_TEST_LEVEL})
  skip_building(${name})
else()
  add_phare_test_build_flags_(${name})
  set(launcher)
  if(testMPI)
    set(launcher mpirun -n ${PHARE_MPI_PROCS} ${PHARE_MPIRUN_POSTFIX})
  endif()
  foreach(case one_direction two_directions)
    add_test(NAME ${name}-${case}
             COMMAND ${launcher} sh ${PHARE_PROJECT_DIR}/res/cmake/gtest_output.sh ./${name}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_exe_paths_(${name}-${case})
    if(testMPI)
      set_test_procs_(${name}-${case} ${PHARE_MPI_PROCS})
    endif()
    set_property(TEST ${name}-${case} APPEND PROPERTY ENVIRONMENT PHARE_TEST_CASE=${case})
    set_property(TEST ${name}-${case} PROPERTY RESOURCE_LOCK ${name})
  endforeach()
endif()
