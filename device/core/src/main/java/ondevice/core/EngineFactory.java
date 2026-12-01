package ondevice.core;

import java.io.File;

public interface EngineFactory {
    Engine open(File model, int threads, String inputName, long[] inputShape, int outputIndex)
            throws Exception;
}
