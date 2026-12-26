cmake_minimum_required (VERSION 3.20.1)

project(test-fully-kinetic-waves)

if(NOT ${PHARE_PROJECT_DIR} STREQUAL ${CMAKE_BINARY_DIR})
  file(GLOB PYFILES "*.py")
  file(COPY ${PYFILES} DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
endif()

if(HighFive)
  ## These test use dump diagnostics so require HighFive!
  # Langmuir, light wave and two-stream, order 1 (~2.5 min, Debug)
  phare_python3_exec(10 test-fully-kinetic-waves waves.py ${CMAKE_CURRENT_BINARY_DIR} 1)
  phare_test_labels(test-fully-kinetic-waves physics)
  # 2D: oblique Langmuir and light waves (both polarizations)
  phare_python3_exec(10 test-fully-kinetic-waves-2d waves_2d.py ${CMAKE_CURRENT_BINARY_DIR} 1)
  phare_test_labels(test-fully-kinetic-waves-2d physics)
  # 2D thermal plasma: the grid scale B_z growth is significant unfiltered and one current
  # filter pass cuts it (~46 s, Debug: two 16^2 runs); the longer runs of energy.py are by hand
  phare_python3_exec(10 test-fully-kinetic-energy-filter energy.py ${CMAKE_CURRENT_BINARY_DIR} --check)
  phare_test_labels(test-fully-kinetic-energy-filter physics)
  # self-force of one particle on one level against the Yee model, order 1 (~10 s, Debug)
  phare_python3_exec(9 test-fully-kinetic-self-force self_force.py ${CMAKE_CURRENT_BINARY_DIR} --check)
  phare_test_labels(test-fully-kinetic-self-force physics)
endif()
