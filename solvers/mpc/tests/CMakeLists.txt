add_executable(ampc_tests test_solvers.cpp)
target_link_libraries(ampc_tests PRIVATE ampc)
target_compile_options(ampc_tests PRIVATE -Wall -Wextra -Wno-psabi -Wno-unknown-pragmas)
foreach(t dense dense_layouts dense_state_box axis axis_infeasible axis_permuted axis_vs_dense cone
        cone_apex cone_cold prepare front_end)
  add_test(NAME ${t} COMMAND ampc_tests ${t})
endforeach()
