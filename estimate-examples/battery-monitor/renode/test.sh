#!/usr/bin/env bash
# Runs the battery monitor's firmware image in Renode and checks what it prints on its serial port.
#
#   drive     the whole recorded drive: every second must match the host's
#   silent    the sensor stops answering for a minute: the same, and it recovers
#   watchdog  the timer stops: the watchdog must restart the firmware
#
# Needs `renode` 1.17 on the PATH, or its path in RENODE. Build the firmware first (`just renode` does).
set -euo pipefail
cd "$(dirname "$0")/../../.."

renode=${RENODE:-renode}
script=$PWD/estimate-examples/battery-monitor/renode/monitor.resc
drive=$PWD/estimate-examples/data/drive.bin
firmware=$PWD/target/thumbv7em-none-eabihf/firmware/estimate-battery-monitor
output=$PWD/target/battery-monitor-renode
rm -rf "$output"
mkdir -p "$output"
# Stop the emulators if this script is stopped.
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT

# Emulates one case: its name, then the Renode commands to run once the board is set up.
emulate() {
    # A script error leaves Renode at its prompt, where the end of stdin or the timeout stops it.
    timeout 600 "$renode" --disable-gui --console --plain \
        -e "\$drive=@$drive; \$firmware=@$firmware; \$serial=@$output/$1.txt; include @$script; $2; quit" \
        > "$output/$1.log" 2>&1 < /dev/null || true
    if ! [ -s "$output/$1.txt" ]; then
        echo "$1: the firmware printed nothing. Renode said:"
        tail -n 20 "$output/$1.log"
        return 1
    fi
}

# Compares a case with the host, and requires every second of it: the name, the seconds, then any
# further arguments for the host.
compare() {
    local name=$1 seconds=$2
    shift 2
    local verdict
    verdict=$(cargo run --quiet --release -p estimate-battery-monitor -- "$@" --compare "$output/$name.txt")
    echo "$name: $verdict"
    [[ $verdict == *"all $seconds seconds" ]]
}

cargo build --quiet --release -p estimate-battery-monitor
emulate drive 'emulation RunFor "7200.5"' &
drive_job=$!
emulate silent 'sysbus.i2c1.sensor Silence 200 260; emulation RunFor "400.5"' &
silent_job=$!
# Clearing TIM2's enable bit stops Embassy's clock, so the monitor never wakes again.
emulate watchdog 'emulation RunFor "10.5"; sysbus WriteDoubleWord 0x40000000 0; emulation RunFor "10"' &
watchdog_job=$!
wait "$drive_job"
wait "$silent_job"
wait "$watchdog_job"

compare drive 7200
compare silent 400 --silent 200 260

starts=$(grep -c '^estimate battery monitor' "$output/watchdog.txt")
restarted=$(awk '/^estimate battery monitor/ { reports = 0 } /^soc / { reports++ } END { print reports }' "$output/watchdog.txt")
if [ "$starts" -ne 2 ] || [ "$restarted" -lt 3 ]; then
    echo "watchdog: expected one restart and new reports, got $starts starts and $restarted reports"
    exit 1
fi
echo "watchdog: the firmware restarted and reported again"
