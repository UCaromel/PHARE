cmake_minimum_required (VERSION 3.20.1)

project(test-fluid-flux-from-moments)

add_executable(${PROJECT_NAME} test_fluid_flux_from_moments.cpp)

target_include_directories(${PROJECT_NAME} PRIVATE
  ${GTEST_INCLUDE_DIRS}
  )

target_link_libraries(${PROJECT_NAME} PRIVATE
  phare_core
  ${GTEST_LIBS})

add_no_mpi_phare_test(${PROJECT_NAME} ${CMAKE_CURRENT_BINARY_DIR})


set(name test-closed-cell-deposit)
add_executable(${name} test_closed_cell_deposit.cpp)
target_include_directories(${name} PRIVATE ${GTEST_INCLUDE_DIRS})
target_link_libraries(${name} PRIVATE phare_core ${GTEST_LIBS})
add_no_mpi_phare_test(${name} ${CMAKE_CURRENT_BINARY_DIR})
