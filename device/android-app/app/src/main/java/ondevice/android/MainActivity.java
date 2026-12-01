package ondevice.android;

import android.app.Activity;
import android.os.Build;
import android.os.Debug;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import com.google.gson.GsonBuilder;

import ondevice.core.Benchmarker;
import ondevice.core.Bundle;
import ondevice.core.DeviceReport;
import ondevice.core.VariantResult;
import ondevice.core.ort.OrtEngineFactory;

import java.io.File;
import java.nio.file.Files;

/**
 * Loads a bundle pushed with adb, benchmarks every variant on this phone, and writes
 * results.json next to the bundle. Pull it back and run `import-device` on the host.
 */
public class MainActivity extends Activity {

    private TextView status;

    @Override
    protected void onCreate(android.os.Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = 48;
        root.setPadding(pad, pad, pad, pad);

        Button run = new Button(this);
        run.setText("Run benchmark");

        status = new TextView(this);
        status.setTextSize(14);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(status);

        root.addView(run);
        root.addView(scroll);
        setContentView(root);

        run.setOnClickListener(v -> startBenchmark());
        status.setText("Bundle folder:\n" + bundleDir().getAbsolutePath()
                + "\n\nPush a bundle with:\nadb push <bundle_dir> "
                + bundleDir().getAbsolutePath() + "\n\nThen tap Run benchmark.");
    }

    private File bundleDir() {
        return new File(getExternalFilesDir(null), "bundle");
    }

    private void startBenchmark() {
        status.setText("Running... keep the screen on and the phone plugged out of charge.");
        new Thread(() -> {
            try {
                File dir = bundleDir();
                if (!new File(dir, "manifest.json").exists()) {
                    post("No bundle found. Push one first (see the instructions above).");
                    return;
                }
                Bundle bundle = Bundle.open(dir);
                Benchmarker.Options opt = new Benchmarker.Options();
                opt.threads = 1;
                opt.warmup = 5;
                opt.runs = 50;

                DeviceReport report = Benchmarker.runAll(
                        bundle,
                        new OrtEngineFactory(),
                        opt,
                        () -> Debug.getPss() / 1024.0,
                        Build.MANUFACTURER + " " + Build.MODEL + " (Android " + Build.VERSION.RELEASE + ")",
                        "onnxruntime-android 1.32.0");

                File out = new File(dir, "results.json");
                Files.writeString(out.toPath(), new GsonBuilder().setPrettyPrinting().create().toJson(report));
                post(summary(report) + "\nSaved: " + out.getAbsolutePath());
            } catch (Exception e) {
                post("Failed: " + e);
            }
        }).start();
    }

    private static String summary(DeviceReport report) {
        StringBuilder sb = new StringBuilder();
        sb.append(report.device).append('\n');
        sb.append(String.format("%-16s %8s %10s %10s%n", "variant", "MB", "metric", "median ms"));
        for (VariantResult v : report.variants) {
            sb.append(String.format("%-16s %8.2f %10.4f %10.2f%n",
                    v.variant, v.size_mb, v.metric, v.latency_median_ms));
        }
        return sb.toString();
    }

    private void post(String text) {
        runOnUiThread(() -> status.setText(text));
    }
}
