package ondevice.core;

import com.google.gson.Gson;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/** A directory produced by export_bundle: manifest, model variants and float32 samples. */
public final class Bundle {
    private final File dir;
    private final Manifest manifest;

    private Bundle(File dir, Manifest manifest) {
        this.dir = dir;
        this.manifest = manifest;
    }

    public static Bundle open(File dir) throws IOException {
        File mf = new File(dir, "manifest.json");
        Manifest m = new Gson().fromJson(
                new String(Files.readAllBytes(mf.toPath()), StandardCharsets.UTF_8), Manifest.class);
        if (m == null || m.samples == null || m.variants == null || m.input_shape == null) {
            throw new IOException("Invalid manifest: " + mf);
        }
        return new Bundle(dir, m);
    }

    public Manifest manifest() {
        return manifest;
    }

    public File file(String relativePath) {
        return new File(dir, relativePath);
    }

    /** Reads sample i as a flat float32 array (little-endian on disk). */
    public float[] readSample(int i) throws IOException {
        byte[] bytes = Files.readAllBytes(file(manifest.samples.get(i).file).toPath());
        int expected = 1;
        for (int d : manifest.input_shape) {
            expected *= d;
        }
        if (bytes.length != expected * 4) {
            throw new IOException("Sample " + i + " has " + bytes.length
                    + " bytes, expected " + expected * 4);
        }
        float[] out = new float[expected];
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        return out;
    }
}
