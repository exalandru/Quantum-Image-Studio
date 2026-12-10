import Darwin
import Foundation

public enum ProcessStats {
    /// `ri_lifetime_max_phys_footprint` of this process (`proc_pid_rusage`, RUSAGE_INFO_V4): the number the install
    /// sheet needs (MLX's own peak counts active buffers only). 0 when the kernel call fails.
    public static func peakFootprintBytes() -> UInt64 {
        var info = rusage_info_v4()
        let r = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
        }
        return r == 0 ? info.ri_lifetime_max_phys_footprint : 0
    }
}
