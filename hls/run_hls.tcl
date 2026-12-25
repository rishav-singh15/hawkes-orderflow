# The Vitis HLS flow. NOT RUN YET: written from AMD's documentation on a machine that has no Vitis.
#   vitis-run --mode hls --tcl run_hls.tcl        2024.2 and later
#   vitis_hls -f run_hls.tcl                      before that
# Run it inside the hls folder on Windows or Linux. Then copy the reports from build/project/*/syn/report,
# sim/report and impl/report into hls/reports, and only then write down latency, resources or timing.

open_project -reset build/project
set_top forecast
add_files forecast.cpp
add_files -tb testbench.cpp -cflags "-std=c++17 -I."

foreach solution {plain pipelined} {
    open_solution -reset $solution -flow_target vivado
    set_part xc7a100tcsg324-1
    create_clock -period 10
    if {$solution eq "pipelined"} {
        set_directive_pipeline forecast
        set_directive_array_partition -type complete -dim 0 forecast z
        set_directive_array_partition -type complete -dim 0 forecast left
        set_directive_array_partition -type complete -dim 0 forecast w
    }
    csim_design
    csynth_design
    cosim_design -argv "3000"
    export_design -flow impl
}
exit
