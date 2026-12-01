package ondevice.core;

public interface MemoryProbe {
    /** Current memory of this process in MB, or NaN if unknown. */
    double rssMb();
}
