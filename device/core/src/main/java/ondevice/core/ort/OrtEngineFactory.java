package ondevice.core.ort;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ondevice.core.Engine;
import ondevice.core.EngineFactory;

import java.io.File;
import java.nio.FloatBuffer;
import java.util.Collections;

/**
 * ONNX Runtime engine. The same class compiles against onnxruntime (desktop JVM) and
 * runs on Android with onnxruntime-android: both expose the ai.onnxruntime API.
 * The consumer (desktop or app) supplies the runtime dependency.
 */
public final class OrtEngineFactory implements EngineFactory {

    @Override
    public Engine open(File model, int threads, String inputName, long[] inputShape,
                       int outputIndex) throws OrtException {
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(threads);
        opts.setInterOpNumThreads(1);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        OrtSession session = env.createSession(model.getAbsolutePath(), opts);
        return new OrtEngine(env, session, inputName, inputShape, outputIndex);
    }

    private static final class OrtEngine implements Engine {
        private final OrtEnvironment env;
        private final OrtSession session;
        private final String inputName;
        private final long[] inputShape;
        private final int outputIndex;

        OrtEngine(OrtEnvironment env, OrtSession session, String inputName, long[] inputShape,
                  int outputIndex) {
            this.env = env;
            this.session = session;
            this.inputName = inputName;
            this.inputShape = inputShape;
            this.outputIndex = outputIndex;
        }

        @Override
        public float[] run(float[] input) {
            try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), inputShape);
                 OrtSession.Result result = session.run(Collections.singletonMap(inputName, tensor))) {
                OnnxTensor out = (OnnxTensor) result.get(outputIndex);
                FloatBuffer buf = out.getFloatBuffer();
                float[] values = new float[buf.remaining()];
                buf.get(values);
                return values;
            } catch (OrtException e) {
                throw new IllegalStateException("Inference failed", e);
            }
        }

        @Override
        public void close() {
            try {
                session.close();
            } catch (OrtException e) {
                throw new IllegalStateException("Failed to close session", e);
            }
        }
    }
}
