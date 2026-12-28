# One executable per benchmark configuration, because TinyMPC fixes all sizes at compile time.
if(NOT EXISTS ${MCU_BENCH_DIR}/ICRA_benchmarks)
  message(FATAL_ERROR "mcu-solver-benchmarks not found, run bench/fetch_benchmarks.sh")
endif()
set(EIGEN_DIR ${MCU_BENCH_DIR}/safety_filter/tinympc_f/tinympc_teensy/lib/tinympc)

# TinyMPC's global functions, renamed per build so that several builds fit in one executable.
set(TINY_FUNCS tiny_solve update_primal backward_pass_grad forward_pass update_slack update_dual
    update_linear_cost termination_condition project_soc reset_dual reset_problem)

set(TINY_FLAGS_o3 -O3)
set(TINY_FLAGS_native -O3 -march=native)
set(TINY_FLAGS_ofast -Ofast -march=native)
set(TINY_FLAGS_euclid -O3 -march=native)

function(add_config family name tiny_src nx nu n extra_opts)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/cfg/${name})
  file(MAKE_DIRECTORY ${dir})
  foreach(f admm.cpp admm.hpp types.hpp)
    configure_file(${tiny_src}/${f} ${dir}/${f} COPYONLY)
  endforeach()
  file(CONFIGURE OUTPUT ${dir}/glob_opts.hpp CONTENT "#pragma once
typedef float tinytype;
#define NSTATES ${nx}
#define NINPUTS ${nu}
#define NHORIZON ${n}
${extra_opts}
")
  set(variants o3 native ofast)
  set(executables bench_${name} bench_${name}_o3)
  if(family STREQUAL rocket)
    # TinyMPC with a corrected cone projection, see bench/README.md.
    file(READ ${tiny_src}/admm.cpp src)
    string(REPLACE "u2 << u1, a/mu;" "tinytype t = (mu * a + s(2)) / (1 + mu * mu);
            u2 << u1 * (mu * t / a), t;" src "${src}")
    string(REPLACE "return 0.5 * (1 + u0/a) * u2;" "return t > 0 ? u2 : cone_origin;" src "${src}")
    string(REPLACE "if (a <= -u0)" "if (mu * a <= -s(2))" src "${src}")
    string(REPLACE "else if (a >= abs(u0))" "else" src "${src}")
    string(REGEX REPLACE "(return t > 0 [^}]*})[^}]*}" "\\1" src "${src}")
    file(CONFIGURE OUTPUT ${dir}/euclid/admm.cpp CONTENT "${src}" @ONLY)
    list(APPEND variants euclid)
    list(APPEND executables bench_${name}_euclid)
  endif()
  foreach(variant ${variants})
    set(lib tiny_${name}_${variant})
    add_library(${lib} OBJECT ${dir}/$<$<STREQUAL:${variant},euclid>:euclid/>admm.cpp)
    target_include_directories(${lib} PRIVATE ${dir} ${EIGEN_DIR})
    target_compile_options(${lib} PRIVATE ${TINY_FLAGS_${variant}} -w)
    foreach(f ${TINY_FUNCS})
      target_compile_definitions(${lib} PRIVATE ${f}=${f}_${variant})
    endforeach()
  endforeach()
  add_executable(bench_${name} bench_main.cpp $<TARGET_OBJECTS:tiny_${name}_native>
                                              $<TARGET_OBJECTS:tiny_${name}_ofast>)
  target_compile_definitions(bench_${name} PRIVATE reset_problem=reset_problem_native)
  foreach(variant o3 euclid)
    if(bench_${name}_${variant} IN_LIST executables)
      add_executable(bench_${name}_${variant} bench_main.cpp
                     $<TARGET_OBJECTS:tiny_${name}_${variant}>)
      target_compile_definitions(bench_${name}_${variant} PRIVATE
        reset_problem=reset_problem_${variant} BASELINE_NAME="tinympc-${variant}"
        BASELINE_SOLVE=tiny_solve_${variant})
    endif()
  endforeach()
  foreach(exe ${executables})
    target_include_directories(${exe} PRIVATE ${dir} ${CMAKE_CURRENT_SOURCE_DIR} ${ARGN}
                                              ${CMAKE_SOURCE_DIR}/include)
    target_include_directories(${exe} SYSTEM PRIVATE ${EIGEN_DIR})
    target_compile_definitions(${exe} PRIVATE FAMILY_HEADER="family_${family}.hpp")
    target_compile_options(${exe} PRIVATE -Wall -Wno-psabi)
    set_target_properties(${exe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  endforeach()
  foreach(exe bench_${name} bench_${name}_euclid)
    if(TARGET ${exe})
      target_link_libraries(${exe} PRIVATE ampc)
    endif()
  endforeach()
endfunction()

# Random tracking QPs: the 24 problem instances shipped with the benchmark suite, and new ones of the
# same sizes if a seed is given. The other two families take the seed at run time.
set(AMPC_HELDOUT_SEED "" CACHE STRING "Seed of additional random problems (needs Python and numpy)")
set(ICRA ${MCU_BENCH_DIR}/ICRA_benchmarks)
file(GLOB probs ${ICRA}/qp_mpc_problem/random_problems/prob_*)
set(HELDOUT ${CMAKE_BINARY_DIR}/heldout)
file(REMOVE_RECURSE ${HELDOUT})
if(AMPC_HELDOUT_SEED)
  execute_process(COMMAND python3 ${CMAKE_SOURCE_DIR}/bench/make_heldout.py
                  --seed ${AMPC_HELDOUT_SEED} --out ${HELDOUT} RESULT_VARIABLE failed)
  if(failed)
    message(FATAL_ERROR "bench/make_heldout.py failed")
  endif()
  file(GLOB heldout ${HELDOUT}/prob_*)
endif()
foreach(p ${probs} ${heldout})
  get_filename_component(b ${p} NAME)
  string(REPLACE "prob_" "icra_" name ${b})
  if(p IN_LIST heldout)
    string(APPEND name "-new")
  endif()
  file(READ ${p}/constants.hpp txt)
  foreach(v NSTATES NINPUTS NHORIZON)
    string(REGEX MATCH "${v} ([0-9]+)" _ "${txt}")
    set(${v} ${CMAKE_MATCH_1})
  endforeach()
  add_config(icra ${name} ${ICRA}/teensy_tinympc2_benchmark/lib/tinympc
             ${NSTATES} ${NINPUTS} ${NHORIZON} "#define NTOTAL 200" ${p})
endforeach()

# Safety filter and rocket landing: the size sweeps of the published result sheets.
set(SF ${MCU_BENCH_DIR}/safety_filter/tinympc_f/tinympc_teensy/lib/tinympc)
foreach(nx 2 4 8 12 16 20 24 28 32)
  math(EXPR nu "${nx} / 2")
  add_config(sf sf_nx_${nx} ${SF} ${nx} ${nu} 10 "")
endforeach()
foreach(n 4 8 10 16 22 30 32 40 50 64 100)
  add_config(sf sf_Nh_${n} ${SF} 10 5 ${n} "")
endforeach()
set(RL ${MCU_BENCH_DIR}/rocket_landing/tinympc)
foreach(n 2 4 8 16 32 64 128 192 256)
  add_config(rocket rocket_Nh_${n} ${RL}/tinympc_generated/src/tinympc 6 3 ${n}
             "#define NUM_INPUT_CONES 1\n#define NUM_STATE_CONES 1\n#define NTOTAL 301"
             ${RL}/tinympc_teensy/src/problem_data)
endforeach()
