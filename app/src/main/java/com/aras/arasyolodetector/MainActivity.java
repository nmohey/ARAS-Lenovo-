package com.aras.arasyolodetector;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.os.AsyncTask;
import android.os.Bundle;
import android.os.Environment;
import android.util.Base64;
import android.view.View;
import android.widget.Button;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Scanner;
import org.json.JSONArray;
import org.json.JSONObject;

public class MainActivity extends AppCompatActivity {

    private static final int PERMISSION_REQUEST_CODE = 100;

    // ── YOLO Models ──
    private static final String[] MODEL_FILES = {
            "yolov8n.tflite",
            "yolo11n.tflite",
            "yolo26n.tflite"
    };
    private static final String[] MODEL_NAMES = {
            "YOLOv8n", "YOLO11n", "YOLO26n"
    };

    // ── Videos ──
    private static final String[] VIDEO_NAMES = {
            "video1_newyork.mp4",
            "test_video4.mp4",
            "video2_london.mp4"
    };

    private static final int RUNS        = 3;
    private static final int VLM_FRAMES  = 30;
    private static final long VLM_DELAY_MS = 500; // 0.5s between frames

    // ── API config ──
    private static final String GROQ_API_KEY     = "";
    private static final String MISTRAL_API_KEY  = "";

    private static final String GROQ_URL    =
            "https://api.groq.com/openai/v1/chat/completions";
    private static final String MISTRAL_URL =
            "https://api.mistral.ai/v1/chat/completions";

    private static final String GROQ_MODEL    =
            "meta-llama/llama-4-scout-17b-16e-instruct";
    private static final String MISTRAL_MODEL =
            "pixtral-12b-2409";

    private static final String VLM_PROMPT =
            "E-bike rider POV. Give ONE short safety instruction "
                    + "to the rider. Be direct and specific. "
                    + "Format: ACTION | REASON. "
                    + "Example: \"Slow down | Bus is braking ahead\". "
                    + "Maximum 8 words total. "
                    + "Only mention external hazards, not the rider.";

    // ── YOLO UI ──
    private Button      btnModelV8, btnModelV11, btnModelV26;
    private Button      btnVideo1, btnVideo2, btnVideo3, btnSave;
    private ProgressBar progressBar;
    private TextView    tvStatus, tvResults, tvCurrentModel;

    // ── VLM UI ──
    private Button      btnApiGroq, btnApiPixtral;
    private Button      btnVlmVideo1, btnVlmVideo2, btnVlmVideo3;
    private Button      btnVlmSave;
    private ProgressBar vlmProgressBar;
    private TextView    tvVlmStatus, tvVlmResults, tvCurrentApi;

    // ── Async Section State ──
    private Button      btnAsyncModelV8, btnAsyncModelV11,
            btnAsyncModelV26;
    private Button      btnAsyncVideo1, btnAsyncVideo2,
            btnAsyncVideo3, btnAsyncSave;
    private ProgressBar asyncProgressBar;
    private TextView    tvAsyncStatus, tvAsyncResults,
            tvAsyncCurrentModel;

    private int           selectedAsyncModelIndex = 2;
    private StringBuilder asyncResultsText = new StringBuilder();
    private JSONArray     asyncResultsJson  = new JSONArray();
    private boolean       hasAsyncResults   = false;
    private int           pendingAsyncVideoIndex = -1;

    // ── Event-Driven Async State ──
    private Button      btnEventModelV8, btnEventModelV11,
            btnEventModelV26;
    private Button      btnEventVideo1, btnEventVideo2,
            btnEventVideo3, btnEventSave;
    private ProgressBar eventProgressBar;
    private TextView    tvEventStatus, tvEventResults,
            tvEventCurrentModel;

    private int           selectedEventModelIndex = 2;
    private StringBuilder eventResultsText = new StringBuilder();
    private JSONArray     eventResultsJson  = new JSONArray();
    private boolean       hasEventResults   = false;
    private int           pendingEventVideoIndex = -1;

    // ── YOLO State ──
    private int          selectedModelIndex = 2;
    private YoloDetector detector;
    private StringBuilder allResultsText = new StringBuilder();
    private JSONArray     allResultsJson  = new JSONArray();
    private boolean       hasResults      = false;
    private int           pendingVideoIndex = -1;

    // ── VLM State ──
    private int           selectedApiIndex  = 0; // 0=Groq, 1=Pixtral
    private StringBuilder vlmResultsText    = new StringBuilder();
    private JSONArray     vlmResultsJson    = new JSONArray();
    private boolean       hasVlmResults     = false;
    private int           pendingVlmVideoIndex = -1;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // ── Bind YOLO UI ──
        btnModelV8     = findViewById(R.id.btnModelV8);
        btnModelV11    = findViewById(R.id.btnModelV11);
        btnModelV26    = findViewById(R.id.btnModelV26);
        btnVideo1      = findViewById(R.id.btnVideo1);
        btnVideo2      = findViewById(R.id.btnVideo2);
        btnVideo3      = findViewById(R.id.btnVideo3);
        btnSave        = findViewById(R.id.btnSave);
        progressBar    = findViewById(R.id.progressBar);
        tvStatus       = findViewById(R.id.tvStatus);
        tvResults      = findViewById(R.id.tvResults);
        tvCurrentModel = findViewById(R.id.tvCurrentModel);

        // ── Bind VLM UI ──
        btnApiGroq      = findViewById(R.id.btnApiGroq);
        btnApiPixtral   = findViewById(R.id.btnApiPixtral);
        btnVlmVideo1    = findViewById(R.id.btnVlmVideo1);
        btnVlmVideo2    = findViewById(R.id.btnVlmVideo2);
        btnVlmVideo3    = findViewById(R.id.btnVlmVideo3);
        btnVlmSave      = findViewById(R.id.btnVlmSave);
        vlmProgressBar  = findViewById(R.id.vlmProgressBar);
        tvVlmStatus     = findViewById(R.id.tvVlmStatus);
        tvVlmResults    = findViewById(R.id.tvVlmResults);
        tvCurrentApi    = findViewById(R.id.tvCurrentApi);

        // ── YOLO listeners ──
        btnModelV8.setOnClickListener(v  -> selectModel(0));
        btnModelV11.setOnClickListener(v -> selectModel(1));
        btnModelV26.setOnClickListener(v -> selectModel(2));
        btnVideo1.setOnClickListener(v -> checkPermissionAndRun(0));
        btnVideo2.setOnClickListener(v -> checkPermissionAndRun(1));
        btnVideo3.setOnClickListener(v -> checkPermissionAndRun(2));
        btnSave.setOnClickListener(v -> saveAndReset());

        // ── VLM listeners ──
        btnApiGroq.setOnClickListener(v    -> selectApi(0));
        btnApiPixtral.setOnClickListener(v -> selectApi(1));
        btnVlmVideo1.setOnClickListener(v ->
                checkPermissionAndRunVlm(0));
        btnVlmVideo2.setOnClickListener(v ->
                checkPermissionAndRunVlm(1));
        btnVlmVideo3.setOnClickListener(v ->
                checkPermissionAndRunVlm(2));
        btnVlmSave.setOnClickListener(v -> saveVlmAndReset());

        // ── Async section bind ──
        btnAsyncModelV8  = findViewById(R.id.btnAsyncModelV8);
        btnAsyncModelV11 = findViewById(R.id.btnAsyncModelV11);
        btnAsyncModelV26 = findViewById(R.id.btnAsyncModelV26);
        btnAsyncVideo1   = findViewById(R.id.btnAsyncVideo1);
        btnAsyncVideo2   = findViewById(R.id.btnAsyncVideo2);
        btnAsyncVideo3   = findViewById(R.id.btnAsyncVideo3);
        btnAsyncSave     = findViewById(R.id.btnAsyncSave);
        asyncProgressBar = findViewById(R.id.asyncProgressBar);
        tvAsyncStatus    = findViewById(R.id.tvAsyncStatus);
        tvAsyncResults   = findViewById(R.id.tvAsyncResults);
        tvAsyncCurrentModel =
                findViewById(R.id.tvAsyncCurrentModel);

        btnAsyncModelV8.setOnClickListener(
                v -> selectAsyncModel(0));
        btnAsyncModelV11.setOnClickListener(
                v -> selectAsyncModel(1));
        btnAsyncModelV26.setOnClickListener(
                v -> selectAsyncModel(2));
        btnAsyncVideo1.setOnClickListener(
                v -> checkPermissionAndRunAsync(0));
        btnAsyncVideo2.setOnClickListener(
                v -> checkPermissionAndRunAsync(1));
        btnAsyncVideo3.setOnClickListener(
                v -> checkPermissionAndRunAsync(2));
        btnAsyncSave.setOnClickListener(
                v -> saveAsyncResults());

        updateAsyncModelButtons();

        // ── Event-driven section bind ──
        btnEventModelV8  = findViewById(R.id.btnEventModelV8);
        btnEventModelV11 = findViewById(R.id.btnEventModelV11);
        btnEventModelV26 = findViewById(R.id.btnEventModelV26);
        btnEventVideo1   = findViewById(R.id.btnEventVideo1);
        btnEventVideo2   = findViewById(R.id.btnEventVideo2);
        btnEventVideo3   = findViewById(R.id.btnEventVideo3);
        btnEventSave     = findViewById(R.id.btnEventSave);
        eventProgressBar = findViewById(R.id.eventProgressBar);
        tvEventStatus    = findViewById(R.id.tvEventStatus);
        tvEventResults   = findViewById(R.id.tvEventResults);
        tvEventCurrentModel =
                findViewById(R.id.tvEventCurrentModel);

        btnEventModelV8.setOnClickListener(
                v -> selectEventModel(0));
        btnEventModelV11.setOnClickListener(
                v -> selectEventModel(1));
        btnEventModelV26.setOnClickListener(
                v -> selectEventModel(2));
        btnEventVideo1.setOnClickListener(
                v -> checkPermissionAndRunEvent(0));
        btnEventVideo2.setOnClickListener(
                v -> checkPermissionAndRunEvent(1));
        btnEventVideo3.setOnClickListener(
                v -> checkPermissionAndRunEvent(2));
        btnEventSave.setOnClickListener(
                v -> saveEventResults());

        updateEventModelButtons();

        // Load default YOLO model
        loadModel(selectedModelIndex);
        updateModelButtons();
        updateApiButtons();
    }

    // ════════════════════════════════════════════════════════════
    // YOLO SECTION
    // ════════════════════════════════════════════════════════════

    private void selectModel(int index) {
        if (index == selectedModelIndex) return;
        selectedModelIndex = index;
        updateModelButtons();
        loadModel(index);
    }

    private void loadModel(int index) {
        if (detector != null) { detector.close(); detector = null; }
        try {
            detector = new YoloDetector(
                    this, MODEL_FILES[index], MODEL_NAMES[index]);
            tvStatus.setText(MODEL_NAMES[index]
                    + " loaded ✓ — Select a video");
            tvCurrentModel.setText(
                    "Active model: " + MODEL_NAMES[index]);
        } catch (Exception e) {
            tvStatus.setText("ERROR loading "
                    + MODEL_NAMES[index] + ": " + e.getMessage());
        }
    }

    private void updateModelButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setButtonStyle(btnModelV8,
                selectedModelIndex == 0, ac, ic, at, it);
        setButtonStyle(btnModelV11,
                selectedModelIndex == 1, ac, ic, at, it);
        setButtonStyle(btnModelV26,
                selectedModelIndex == 2, ac, ic, at, it);
    }

    private void checkPermissionAndRun(int videoIndex) {
        if (ContextCompat.checkSelfPermission(this,
                Manifest.permission.READ_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            pendingVideoIndex = videoIndex;
            ActivityCompat.requestPermissions(this,
                    new String[]{
                            Manifest.permission.READ_EXTERNAL_STORAGE,
                            Manifest.permission.WRITE_EXTERNAL_STORAGE},
                    PERMISSION_REQUEST_CODE);
        } else {
            runVideo(videoIndex);
        }
    }

    private void runVideo(int videoIndex) {
        if (detector == null) {
            tvStatus.setText(
                    "❌ No model loaded — select a model first");
            return;
        }
        File videoFile = findVideoFile(
                VIDEO_NAMES[videoIndex]);
        if (videoFile == null) {
            tvStatus.setText("❌ Not found: "
                    + VIDEO_NAMES[videoIndex]
                    + "\nPlace video in Downloads folder");
            return;
        }
        setYoloButtonsEnabled(false);
        progressBar.setVisibility(View.VISIBLE);
        new YoloTask(videoFile,
                VIDEO_NAMES[videoIndex],
                detector.getModelName()).execute();
    }

    private class YoloTask
            extends AsyncTask<Void, String, String> {
        private final File   videoFile;
        private final String videoName;
        private final String modelName;

        YoloTask(File f, String vn, String mn) {
            videoFile = f; videoName = vn; modelName = mn;
        }

        @Override
        protected String doInBackground(Void... v) {
            StringBuilder sb = new StringBuilder();
            try {
                publishProgress("Extracting frames from "
                        + videoName + "...");
                List<Bitmap> frames =
                        extractFrames(videoFile, -1);
                publishProgress("Extracted "
                        + frames.size() + " frames");

                List<Double> runAvgs = new ArrayList<>();
                JSONArray    runsArr = new JSONArray();

                for (int run = 1; run <= RUNS; run++) {
                    publishProgress(modelName + " | Run "
                            + run + "/" + RUNS
                            + " — " + videoName);
                    List<Long>    lats   = new ArrayList<>();
                    List<Integer> detCts = new ArrayList<>();
                    JSONArray     frmArr = new JSONArray();

                    for (int i = 0; i < frames.size(); i++) {
                        long start = System.currentTimeMillis();
                        List<YoloDetector.Detection> dets =
                                detector.detect(frames.get(i));
                        long lat = System.currentTimeMillis()
                                - start;

                        lats.add(lat);
                        detCts.add(dets.size());

                        // Build detection string
                        // (kept for reference, also used in JSON)
                        StringBuilder ds = new StringBuilder();
                        for (YoloDetector.Detection d : dets) {
                            if (ds.length() > 0) ds.append(", ");
                            ds.append(d.label)
                                    .append("(")
                                    .append(String.format(
                                            "%.2f", d.confidence))
                                    .append(")");
                        }

                        // Generate rule-based advice
                        String yoloAdvice = generateYoloAdvice(dets);

                        publishProgress(String.format(
                                "  Run %d | Frame %2d/%d"
                                        + " | %4dms | %d obj"
                                        + " | %s | %s",
                                run, i+1, frames.size(),
                                lat, dets.size(),
                                ds.length() > 0
                                        ? ds.toString() : "none",
                                yoloAdvice));

                        JSONObject fo = new JSONObject();
                        fo.put("frame",        i+1);
                        fo.put("time_s",       i);
                        fo.put("latency_ms",   lat);
                        fo.put("n_detections", dets.size());
                        fo.put("detections",   ds.toString());
                        fo.put("advice",       yoloAdvice);
                        frmArr.put(fo);
                    }

                    double avg = mean(lats);
                    double std = std(lats);
                    double mn  = min(lats);
                    double mx  = max(lats);
                    double fps = avg > 0 ? 1000.0/avg : 0;
                    double ad  = meanInt(detCts);
                    runAvgs.add(avg);

                    String sum = String.format(
                            "Run %d: Avg=%.1fms"
                                    + " StdDev=%.1fms"
                                    + " Min=%.0fms Max=%.0fms"
                                    + " FPS=%.2f AvgDets=%.1f",
                            run, avg, std, mn, mx, fps, ad);
                    publishProgress(sum);
                    sb.append(sum).append("\n");

                    JSONObject ro = new JSONObject();
                    ro.put("run",            run);
                    ro.put("avg_latency_ms",
                            Math.round(avg*10)/10.0);
                    ro.put("std_latency_ms",
                            Math.round(std*10)/10.0);
                    ro.put("min_latency_ms", mn);
                    ro.put("max_latency_ms", mx);
                    ro.put("fps_equiv",
                            Math.round(fps*100)/100.0);
                    ro.put("avg_detections",
                            Math.round(ad*10)/10.0);
                    ro.put("n_frames", frames.size());
                    ro.put("frames",   frmArr);
                    runsArr.put(ro);
                }

                double oa  = mean2(runAvgs);
                double of  = oa > 0 ? 1000.0/oa : 0;
                String ovr = String.format(
                        "OVERALL %s | %s:"
                                + " Avg=%.1fms FPS=%.2f",
                        modelName, videoName, oa, of);
                publishProgress(ovr);
                sb.append(ovr).append("\n\n");

                JSONObject vr = new JSONObject();
                vr.put("model",         modelName);
                vr.put("video",         videoName);
                vr.put("total_frames",  frames.size());
                vr.put("runs",          runsArr);
                vr.put("overall_avg_ms",
                        Math.round(oa*10)/10.0);
                vr.put("overall_fps",
                        Math.round(of*100)/100.0);
                allResultsJson.put(vr);
                for (Bitmap b : frames) b.recycle();

            } catch (Exception e) {
                sb.append("ERROR: ").append(e.getMessage());
            }
            return sb.toString();
        }

        @Override
        protected void onProgressUpdate(String... v) {
            tvStatus.setText(v[0]);
        }

        @Override
        protected void onPostExecute(String result) {
            allResultsText
                    .append("=== ").append(modelName)
                    .append(" | ").append(videoName)
                    .append(" ===\n").append(result)
                    .append("\n");
            tvResults.setText(allResultsText.toString());
            progressBar.setVisibility(View.GONE);
            setYoloButtonsEnabled(true);
            hasResults = true;
            btnSave.setVisibility(View.VISIBLE);
            tvStatus.setText("✅ Done — "
                    + modelName + " | " + videoName);
        }
    }

    private void saveAndReset() {
        if (!hasResults) return;
        try {
            String mn = MODEL_NAMES[selectedModelIndex];
            String ms = mn.toLowerCase().replace(".", "");
            String ts = new SimpleDateFormat(
                    "yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date());
            File dl = getDownloadsFolder();
            String base = "aras_" + ms + "_" + ts;

            // TXT
            File txt = new File(dl, base + ".txt");
            FileWriter fw = new FileWriter(txt);
            fw.write("ARAS — YOLO Phone Experiment\n");
            fw.write("Model: " + mn + "\n");
            fw.write("Device: Lenovo Phab2 Pro"
                    + " (Snapdragon 652)\n");
            fw.write("Date: " + new Date() + "\n");
            fw.write("Input: 320x320 float32"
                    + " | Conf: 0.40\n\n");
            fw.write("SUMMARY\n");
            fw.write(allResultsText.toString());
            fw.write("\nDETAILED FRAME RESULTS\n");
            writeDetailedFrames(fw, allResultsJson);
            fw.close();

            // JSON
            File json = new File(dl, base + ".json");
            FileWriter jw = new FileWriter(json);
            JSONObject root = new JSONObject();
            root.put("experiment", "Phone YOLO");
            root.put("model",      mn);
            root.put("device",     "Lenovo Phab2 Pro");
            root.put("cpu",        "Snapdragon 652");
            root.put("input_size", 320);
            root.put("conf_thresh", 0.40);
            root.put("timestamp",  ts);
            root.put("results",    allResultsJson);
            jw.write(root.toString(2));
            jw.close();

            Toast.makeText(this,
                    "Saved: " + base + ".txt\nReset done!",
                    Toast.LENGTH_LONG).show();

            allResultsText = new StringBuilder();
            allResultsJson  = new JSONArray();
            hasResults      = false;
            tvResults.setText("");
            btnSave.setVisibility(View.GONE);
            tvStatus.setText(
                    "✅ Saved! Select next model");

        } catch (Exception e) {
            Toast.makeText(this,
                    "Save error: " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }

    // ════════════════════════════════════════════════════════════
    // VLM SECTION
    // ════════════════════════════════════════════════════════════

    private void selectApi(int index) {
        selectedApiIndex = index;
        updateApiButtons();
    }

    private void updateApiButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setButtonStyle(btnApiGroq,
                selectedApiIndex == 0, ac, ic, at, it);
        setButtonStyle(btnApiPixtral,
                selectedApiIndex == 1, ac, ic, at, it);

        String[] names = {
                "Groq (Llama-4-Scout)",
                "Mistral (Pixtral-12B)"
        };
        tvCurrentApi.setText(
                "Active API: " + names[selectedApiIndex]);
    }

    private void checkPermissionAndRunVlm(int videoIndex) {
        if (ContextCompat.checkSelfPermission(this,
                Manifest.permission.READ_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            pendingVlmVideoIndex = videoIndex;
            ActivityCompat.requestPermissions(this,
                    new String[]{
                            Manifest.permission.READ_EXTERNAL_STORAGE,
                            Manifest.permission.WRITE_EXTERNAL_STORAGE},
                    PERMISSION_REQUEST_CODE);
        } else {
            runVlm(videoIndex);
        }
    }

    private void runVlm(int videoIndex) {
        File videoFile = findVideoFile(
                VIDEO_NAMES[videoIndex]);
        if (videoFile == null) {
            tvVlmStatus.setText("❌ Not found: "
                    + VIDEO_NAMES[videoIndex]);
            return;
        }
        setVlmButtonsEnabled(false);
        vlmProgressBar.setVisibility(View.VISIBLE);
        new VlmTask(videoFile,
                VIDEO_NAMES[videoIndex],
                selectedApiIndex).execute();
    }

    private class VlmTask
            extends AsyncTask<Void, String, String> {
        private final File   videoFile;
        private final String videoName;
        private final int    apiIndex;

        VlmTask(File f, String vn, int ai) {
            videoFile = f; videoName = vn; apiIndex = ai;
        }

        @Override
        protected String doInBackground(Void... v) {
            StringBuilder sb = new StringBuilder();
            String[] apiNames = {
                    "Groq (Llama-4-Scout)",
                    "Mistral (Pixtral-12B)"
            };
            String apiName = apiNames[apiIndex];

            try {
                publishProgress(
                        "Extracting first " + VLM_FRAMES
                                + " frames from " + videoName + "...");
                List<Bitmap> frames =
                        extractFrames(videoFile, VLM_FRAMES);
                publishProgress("Extracted "
                        + frames.size()
                        + " frames — calling " + apiName);

                List<Long>   lats     = new ArrayList<>();
                List<String> advices  = new ArrayList<>();
                JSONArray    frmArr   = new JSONArray();
                int          successes = 0;
                int          fmtOk    = 0;

                for (int i = 0;
                     i < frames.size(); i++) {
                    publishProgress(String.format(
                            "%s | Frame %d/%d | t=%ds",
                            apiName, i+1,
                            frames.size(), i));

                    // Encode frame as base64 JPEG
                    String b64 =
                            bitmapToBase64(frames.get(i));

                    long start =
                            System.currentTimeMillis();
                    String advice = apiIndex == 0
                            ? callGroq(b64)
                            : callPixtral(b64);
                    long lat =
                            System.currentTimeMillis()
                                    - start;

                    boolean ok = advice != null
                            && !advice.startsWith("ERROR");
                    if (ok) {
                        successes++;
                        lats.add(lat);
                        advices.add(advice);
                        if (advice.contains("|"))
                            fmtOk++;
                    } else {
                        advices.add(
                                advice != null
                                        ? advice : "ERROR");
                        lats.add(lat);
                    }

                    String line = String.format(
                            "  Frame %2d | t=%2ds"
                                    + " | %4dms | %s",
                            i+1, i, lat,
                            ok ? advice : "❌ " + advice);
                    publishProgress(line);
                    sb.append(line).append("\n");

                    JSONObject fo = new JSONObject();
                    fo.put("frame",      i+1);
                    fo.put("time_s",     i);
                    fo.put("latency_ms", lat);
                    fo.put("advice",
                            advice != null ? advice : "");
                    fo.put("success",    ok);
                    fo.put("format_ok",
                            ok && advice.contains("|"));
                    frmArr.put(fo);

                    // 0.5s delay between frames
                    if (i < frames.size()-1) {
                        try {
                            Thread.sleep(VLM_DELAY_MS);
                        } catch (InterruptedException e) {
                            Thread.currentThread()
                                    .interrupt();
                        }
                    }
                }

                // Stats
                double avg = mean(lats);
                double std = std(lats);
                double fps = avg > 0 ? 1000.0/avg : 0;
                double sr  = frames.isEmpty() ? 0
                        : successes * 100.0
                        / frames.size();
                double fr  = successes == 0 ? 0
                        : fmtOk * 100.0 / successes;

                String sum = String.format(
                        "\nSUMMARY %s | %s:\n"
                                + "  Avg=%.1fms StdDev=%.1fms"
                                + " FPS=%.2f\n"
                                + "  Success=%.0f%%"
                                + " FormatOK=%.0f%%\n",
                        apiName, videoName,
                        avg, std, fps, sr, fr);
                publishProgress(sum.trim());
                sb.append(sum);

                JSONObject vr = new JSONObject();
                vr.put("api",           apiName);
                vr.put("video",         videoName);
                vr.put("n_frames",      frames.size());
                vr.put("avg_latency_ms",
                        Math.round(avg*10)/10.0);
                vr.put("std_latency_ms",
                        Math.round(std*10)/10.0);
                vr.put("fps_equiv",
                        Math.round(fps*100)/100.0);
                vr.put("success_rate",
                        Math.round(sr*10)/10.0);
                vr.put("format_compliance",
                        Math.round(fr*10)/10.0);
                vr.put("frames", frmArr);
                vlmResultsJson.put(vr);

                for (Bitmap b : frames) b.recycle();

            } catch (Exception e) {
                sb.append("ERROR: ").append(e.getMessage());
            }
            return sb.toString();
        }

        @Override
        protected void onProgressUpdate(String... v) {
            tvVlmStatus.setText(v[0]);
        }

        @Override
        protected void onPostExecute(String result) {
            String[] apiNames = {
                    "Groq", "Pixtral"
            };
            vlmResultsText
                    .append("=== ")
                    .append(apiNames[apiIndex])
                    .append(" | ").append(videoName)
                    .append(" ===\n")
                    .append(result).append("\n");
            tvVlmResults.setText(
                    vlmResultsText.toString());
            vlmProgressBar.setVisibility(View.GONE);
            setVlmButtonsEnabled(true);
            hasVlmResults = true;
            btnVlmSave.setVisibility(View.VISIBLE);
            tvVlmStatus.setText(
                    "✅ Done — "
                            + apiNames[apiIndex]
                            + " | " + videoName);
        }
    }

    // ════════════════════════════════════════════════
// ASYNC YOLO + PIXTRAL SECTION
// ════════════════════════════════════════════════

    private void selectAsyncModel(int index) {
        selectedAsyncModelIndex = index;
        updateAsyncModelButtons();
    }

    private void updateAsyncModelButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setButtonStyle(btnAsyncModelV8,
                selectedAsyncModelIndex == 0, ac, ic, at, it);
        setButtonStyle(btnAsyncModelV11,
                selectedAsyncModelIndex == 1, ac, ic, at, it);
        setButtonStyle(btnAsyncModelV26,
                selectedAsyncModelIndex == 2, ac, ic, at, it);
        tvAsyncCurrentModel.setText("Active: "
                + MODEL_NAMES[selectedAsyncModelIndex]
                + " + Pixtral-12B");
    }

    private void checkPermissionAndRunAsync(int videoIndex) {
        if (ContextCompat.checkSelfPermission(this,
                Manifest.permission.READ_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            pendingAsyncVideoIndex = videoIndex;
            ActivityCompat.requestPermissions(this,
                    new String[]{
                            Manifest.permission.READ_EXTERNAL_STORAGE,
                            Manifest.permission.WRITE_EXTERNAL_STORAGE},
                    PERMISSION_REQUEST_CODE);
        } else {
            runAsync(videoIndex);
        }
    }

    private void runAsync(int videoIndex) {
        // Load the selected model for async section
        if (detector == null
                || !detector.getModelName().equals(
                MODEL_NAMES[selectedAsyncModelIndex])) {
            try {
                if (detector != null) detector.close();
                detector = new YoloDetector(
                        this,
                        MODEL_FILES[selectedAsyncModelIndex],
                        MODEL_NAMES[selectedAsyncModelIndex]);
            } catch (Exception e) {
                tvAsyncStatus.setText(
                        "❌ Error loading model: "
                                + e.getMessage());
                return;
            }
        }

        File videoFile = findVideoFile(
                VIDEO_NAMES[videoIndex]);
        if (videoFile == null) {
            tvAsyncStatus.setText("❌ Not found: "
                    + VIDEO_NAMES[videoIndex]);
            return;
        }

        setAsyncButtonsEnabled(false);
        asyncProgressBar.setVisibility(View.VISIBLE);
        new AsyncYoloPixtralTask(
                videoFile,
                VIDEO_NAMES[videoIndex],
                MODEL_NAMES[selectedAsyncModelIndex]).execute();
    }

// ── Rule-based YOLO advice ───────────────────────

    private String generateYoloAdvice(
            List<YoloDetector.Detection> dets) {
        if (dets == null || dets.isEmpty())
            return "Clear | No hazards detected";

        // Check by priority
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("person")
                    && d.confidence >= 0.40f)
                return "Stop immediately"
                        + " | Pedestrian crossing your path";
        }
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("bicycle")
                    && d.confidence >= 0.40f)
                return "Share road | Cyclist nearby";
        }
        for (YoloDetector.Detection d : dets) {
            if ((d.label.equals("bus")
                    || d.label.equals("truck"))
                    && d.confidence >= 0.40f)
                return "Keep distance"
                        + " | Large vehicle ahead";
        }
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("car")
                    && d.confidence >= 0.70f)
                return "Slow down | Vehicle ahead";
        }
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("car")
                    && d.confidence >= 0.40f)
                return "Stay alert | Vehicle in scene";
        }
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("traffic light")
                    && d.confidence >= 0.40f)
                return "Check signal"
                        + " | Traffic light ahead";
        }
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("stop sign")
                    && d.confidence >= 0.40f)
                return "Prepare to stop"
                        + " | Stop sign ahead";
        }
        for (YoloDetector.Detection d : dets) {
            if (d.label.equals("motorcycle")
                    && d.confidence >= 0.40f)
                return "Be aware | Motorcycle nearby";
        }
        return "Clear | No hazards detected";
    }

// ── Build Pixtral prompt with YOLO context ───────

    private String buildAsyncPrompt(
            List<YoloDetector.Detection> dets) {
        StringBuilder sb = new StringBuilder();
        sb.append("E-bike rider POV. ");

        if (dets != null && !dets.isEmpty()) {
            sb.append("YOLO detected: ");
            for (int i = 0; i < Math.min(dets.size(), 5);
                 i++) {
                if (i > 0) sb.append(", ");
                sb.append(dets.get(i).label)
                        .append("(")
                        .append(String.format("%.2f",
                                dets.get(i).confidence))
                        .append(")");
            }
            sb.append(". ");
        } else {
            sb.append(
                    "YOLO detected no objects above threshold. "
                            + "Scan the scene carefully. ");
        }

        sb.append("Give ONE short safety instruction "
                + "to the rider. Be direct and specific. "
                + "Format: ACTION | REASON. "
                + "Example: \"Slow down | Bus is braking "
                + "ahead\". Maximum 8 words total. "
                + "Only mention external hazards, "
                + "not the rider.");

        return sb.toString();
    }

// ── AsyncTask ────────────────────────────────────

    private class AsyncYoloPixtralTask
            extends AsyncTask<Void, String, String> {

        private static final int FRAMES_LIMIT    = 30;
        private static final int PIXTRAL_EVERY   = 5;

        private final File   videoFile;
        private final String videoName;
        private final String modelName;

        // Shared between YOLO thread and Pixtral thread
        private volatile String latestPixtralAdvice = null;
        private volatile int    latestPixtralFrame  = -1;
        private volatile boolean pixtralPending     = false;

        AsyncYoloPixtralTask(File f, String vn, String mn) {
            videoFile = f; videoName = vn; modelName = mn;
        }

        @Override
        protected String doInBackground(Void... v) {
            StringBuilder sb = new StringBuilder();
            JSONArray framesArr = new JSONArray();

            try {
                publishProgress(
                        "Extracting frames from "
                                + videoName + "...");
                List<Bitmap> frames =
                        extractFrames(videoFile, FRAMES_LIMIT);
                publishProgress("Extracted "
                        + frames.size()
                        + " frames — starting hybrid run");

                List<Long>   yoloLats  = new ArrayList<>();
                List<Long>   pixLats   = new ArrayList<>();
                int          pixCalls  = 0;
                int          pixOk     = 0;

                // Holds the Pixtral result to display
                // in the NEXT frame
                String pendingAdviceForNextFrame = null;
                int    pendingAdviceFromFrame    = -1;
                long   pendingPixtralLat         = 0;

                for (int i = 0; i < frames.size(); i++) {
                    int frameNum = i + 1;
                    Bitmap frame = frames.get(i);

                    // ── YOLO inference ──
                    long yStart =
                            System.currentTimeMillis();
                    List<YoloDetector.Detection> dets =
                            detector.detect(frame);
                    long yLat =
                            System.currentTimeMillis() - yStart;
                    yoloLats.add(yLat);

//                    // ── Build detection string ──
                    StringBuilder ds = new StringBuilder();
                    for (YoloDetector.Detection d : dets) {
                        if (ds.length() > 0)
                            ds.append(", ");
                        ds.append(d.label)
                                .append("(")
                                .append(String.format(
                                        "%.2f", d.confidence))
                                .append(")");
                    }

                    // ── Determine advice for this frame ──
                    String adviceSource;
                    String advice;

                    if (pendingAdviceForNextFrame != null) {
                        // Pixtral result from previous frame
                        // is ready — override for this frame
                        advice = pendingAdviceForNextFrame;
                        adviceSource = "PIXTRAL";
                        pixLats.add(pendingPixtralLat);
                        pixOk++;
                        pendingAdviceForNextFrame = null;
                    } else {
                        // Use YOLO rule-based advice
                        advice = generateYoloAdvice(dets);
                        adviceSource = "YOLO";
                    }

                    // ── Log frame ──
                    String pixtralNote =
                            (i % PIXTRAL_EVERY == 4)
                                    ? " [Pixtral called]" : "";
                    String line = String.format(
                            "  Frame %2d | %4dms | %s | "
                                    + "%s: %s%s",
                            frameNum, yLat,
                            ds.length() > 0
                                    ? ds.toString() : "none",
                            adviceSource.equals("PIXTRAL")
                                    ? "🤖 PIXTRAL" : "⚡ YOLO",
                            advice,
                            pixtralNote);
                    publishProgress(line);
                    sb.append(line).append("\n");

                    // ── Record JSON ──
                    try {
                        JSONObject fo = new JSONObject();
                        fo.put("frame",         frameNum);
                        fo.put("time_s",        i);
                        fo.put("yolo_ms",       yLat);
                        fo.put("detections",    ds.toString());
                        fo.put("advice_source", adviceSource);
                        fo.put("advice",        advice);
                        fo.put("pixtral_called",
                                i % PIXTRAL_EVERY == 4);
                        framesArr.put(fo);
                    } catch (Exception ignored) {}

                    // ── Launch Pixtral every 5 frames ──
                    // Frame indices 4, 9, 14, 19, 24, 29
                    if (i % PIXTRAL_EVERY == 4
                            && i < frames.size() - 1) {
                        pixCalls++;
                        final String prompt =
                                buildAsyncPrompt(dets);
                        final String b64 =
                                bitmapToBase64(frame);
                        final int calledOnFrame = frameNum;

                        // Run Pixtral on a background thread
                        final long[] pixLatHolder = {0};
                        final String[] pixResultHolder =
                                {null};
                        Thread pixThread = new Thread(() -> {
                            long pStart =
                                    System.currentTimeMillis();
                            String result =
                                    callPixtralWithPrompt(
                                            b64, prompt);
                            pixLatHolder[0] =
                                    System.currentTimeMillis()
                                            - pStart;
                            pixResultHolder[0] = result;
                        });
                        pixThread.start();

                        // Wait for Pixtral to finish
                        // (it should be done by next frame)
                        try {
                            pixThread.join(4000); // 4s max
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                        }

                        if (pixResultHolder[0] != null
                                && !pixResultHolder[0]
                                .startsWith("ERROR")) {
                            pendingAdviceForNextFrame =
                                    pixResultHolder[0];
                            pendingAdviceFromFrame =
                                    calledOnFrame;
                            pendingPixtralLat =
                                    pixLatHolder[0];
                            publishProgress(
                                    "  → Pixtral response "
                                            + "(" + pixLatHolder[0]
                                            + "ms): "
                                            + pixResultHolder[0]);
                        } else {
                            publishProgress(
                                    "  → Pixtral error: "
                                            + pixResultHolder[0]);
                        }
                    }
                }

                // ── Summary stats ──
                double yAvg = mean(yoloLats);
                double yStd = std(yoloLats);
                double yFps = yAvg > 0
                        ? 1000.0 / yAvg : 0;
                double pAvg = 0;
                if (!pixLats.isEmpty()) {
                    double pSum = 0;
                    for (long x : pixLats) pSum += x;
                    pAvg = pSum / pixLats.size();
                }

                String summary = String.format(
                        "\nSUMMARY %s + Pixtral | %s:\n"
                                + "  YOLO: Avg=%.1fms"
                                + " StdDev=%.1fms FPS=%.2f\n"
                                + "  Pixtral: %d calls, "
                                + "%d successful, "
                                + "Avg=%.1fms\n",
                        modelName, videoName,
                        yAvg, yStd, yFps,
                        pixCalls, pixOk, pAvg);
                publishProgress(summary.trim());
                sb.append(summary);

                // ── Save to JSON ──
                try {
                    JSONObject result = new JSONObject();
                    result.put("model",        modelName);
                    result.put("vlm",          "Pixtral-12B");
                    result.put("video",        videoName);
                    result.put("n_frames",     frames.size());
                    result.put("pixtral_every",PIXTRAL_EVERY);
                    result.put("yolo_avg_ms",
                            Math.round(yAvg*10)/10.0);
                    result.put("yolo_std_ms",
                            Math.round(yStd*10)/10.0);
                    result.put("yolo_fps",
                            Math.round(yFps*100)/100.0);
                    result.put("pixtral_calls",  pixCalls);
                    result.put("pixtral_ok",     pixOk);
                    result.put("pixtral_avg_ms",
                            Math.round(pAvg*10)/10.0);
                    result.put("frames", framesArr);
                    asyncResultsJson.put(result);
                } catch (Exception ignored) {}

                for (Bitmap b : frames) b.recycle();

            } catch (Exception e) {
                sb.append("ERROR: ").append(e.getMessage());
            }
            return sb.toString();
        }

        @Override
        protected void onProgressUpdate(String... v) {
            tvAsyncStatus.setText(v[0]);
        }

        @Override
        protected void onPostExecute(String result) {
            asyncResultsText
                    .append("=== ")
                    .append(modelName)
                    .append(" + Pixtral | ")
                    .append(videoName)
                    .append(" ===\n")
                    .append(result).append("\n");
            tvAsyncResults.setText(
                    asyncResultsText.toString());
            asyncProgressBar.setVisibility(View.GONE);
            setAsyncButtonsEnabled(true);
            hasAsyncResults = true;
            btnAsyncSave.setVisibility(View.VISIBLE);
            tvAsyncStatus.setText(
                    "✅ Done — " + modelName
                            + " + Pixtral | " + videoName);
        }
    }

// ── Pixtral call with custom prompt ─────────────

    private String callPixtralWithPrompt(
            String base64Image, String prompt) {
        try {
            JSONObject imageUrl = new JSONObject();
            imageUrl.put("url",
                    "data:image/jpeg;base64," + base64Image);

            JSONObject imageContent = new JSONObject();
            imageContent.put("type",      "image_url");
            imageContent.put("image_url", imageUrl);

            JSONObject textContent = new JSONObject();
            textContent.put("type", "text");
            textContent.put("text", prompt);

            JSONArray content = new JSONArray();
            content.put(imageContent);
            content.put(textContent);

            JSONObject message = new JSONObject();
            message.put("role",    "user");
            message.put("content", content);

            JSONArray messages = new JSONArray();
            messages.put(message);

            JSONObject body = new JSONObject();
            body.put("model",       MISTRAL_MODEL);
            body.put("messages",    messages);
            body.put("max_tokens",  25);
            body.put("temperature", 0.1);

            return callApi(
                    MISTRAL_URL, MISTRAL_API_KEY,
                    body.toString());
        } catch (Exception e) {
            return "ERROR: " + e.getMessage();
        }
    }

// ── Save async results ───────────────────────────

    private void saveAsyncResults() {
        if (!hasAsyncResults) return;
        try {
            String mn =
                    MODEL_NAMES[selectedAsyncModelIndex];
            String ms = mn.toLowerCase()
                    .replace(".", "");
            String ts = new SimpleDateFormat(
                    "yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date());
            File dl = getDownloadsFolder();
            String base = "aras_async_"
                    + ms + "_pixtral_" + ts;

            // TXT
            File txt = new File(dl, base + ".txt");
            FileWriter fw = new FileWriter(txt);
            fw.write("ARAS — YOLO + Pixtral"
                    + " Async Phone Experiment\n");
            fw.write("YOLO Model: " + mn + "\n");
            fw.write("VLM: Pixtral-12B (async,"
                    + " every 5 frames)\n");
            fw.write("Device: Lenovo Phab2 Pro\n");
            fw.write("Date: " + new Date() + "\n\n");
            fw.write("LEGEND:\n");
            fw.write("  ⚡ YOLO = rule-based advice\n");
            fw.write("  🤖 PIXTRAL = VLM override"
                    + " (next frame after call)\n\n");
            fw.write(asyncResultsText.toString());
            fw.close();

            // JSON
            File json = new File(dl, base + ".json");
            FileWriter jw = new FileWriter(json);
            JSONObject root = new JSONObject();
            root.put("experiment",
                    "Phone Async YOLO + Pixtral");
            root.put("device",
                    "Lenovo Phab2 Pro");
            root.put("timestamp", ts);
            root.put("results",   asyncResultsJson);
            jw.write(root.toString(2));
            jw.close();

            Toast.makeText(this,
                    "Saved: " + base + ".txt\nReset done!",
                    Toast.LENGTH_LONG).show();

            // ── Reset ──
            asyncResultsText  = new StringBuilder();
            asyncResultsJson  = new JSONArray();
            hasAsyncResults   = false;
            tvAsyncResults.setText("");
            btnAsyncSave.setVisibility(View.GONE);
            tvAsyncStatus.setText(
                    "✅ Saved! Select next model or video");

        } catch (Exception e) {
            Toast.makeText(this,
                    "Save error: " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }

    private void setAsyncButtonsEnabled(boolean en) {
        btnAsyncModelV8.setEnabled(en);
        btnAsyncModelV11.setEnabled(en);
        btnAsyncModelV26.setEnabled(en);
        btnAsyncVideo1.setEnabled(en);
        btnAsyncVideo2.setEnabled(en);
        btnAsyncVideo3.setEnabled(en);
    }

    // ── Groq API call ────────────────────────────────────────────

    private String callGroq(String base64Image) {
        try {
            JSONObject imageUrl = new JSONObject();
            imageUrl.put("url",
                    "data:image/jpeg;base64," + base64Image);

            JSONObject imageContent = new JSONObject();
            imageContent.put("type",      "image_url");
            imageContent.put("image_url", imageUrl);

            JSONObject textContent = new JSONObject();
            textContent.put("type", "text");
            textContent.put("text", VLM_PROMPT);

            JSONArray content = new JSONArray();
            content.put(imageContent);
            content.put(textContent);

            JSONObject message = new JSONObject();
            message.put("role",    "user");
            message.put("content", content);

            JSONArray messages = new JSONArray();
            messages.put(message);

            JSONObject body = new JSONObject();
            body.put("model",       GROQ_MODEL);
            body.put("messages",    messages);
            body.put("max_tokens",  25);
            body.put("temperature", 0.1);

            return callApi(GROQ_URL, GROQ_API_KEY,
                    body.toString());
        } catch (Exception e) {
            return "ERROR: " + e.getMessage();
        }
    }

    // ── Pixtral API call ─────────────────────────────────────────

    private String callPixtral(String base64Image) {
        try {
            JSONObject imageUrl = new JSONObject();
            imageUrl.put("url",
                    "data:image/jpeg;base64," + base64Image);

            JSONObject imageContent = new JSONObject();
            imageContent.put("type",      "image_url");
            imageContent.put("image_url", imageUrl);

            JSONObject textContent = new JSONObject();
            textContent.put("type", "text");
            textContent.put("text", VLM_PROMPT);

            JSONArray content = new JSONArray();
            content.put(imageContent);
            content.put(textContent);

            JSONObject message = new JSONObject();
            message.put("role",    "user");
            message.put("content", content);

            JSONArray messages = new JSONArray();
            messages.put(message);

            JSONObject body = new JSONObject();
            body.put("model",       MISTRAL_MODEL);
            body.put("messages",    messages);
            body.put("max_tokens",  25);
            body.put("temperature", 0.1);

            return callApi(MISTRAL_URL, MISTRAL_API_KEY,
                    body.toString());
        } catch (Exception e) {
            return "ERROR: " + e.getMessage();
        }
    }

    // ── Generic HTTP call ─────────────────────────────────────────

    private String callApi(String apiUrl,
                           String apiKey, String body) {
        try {
            URL url = new URL(apiUrl);
            HttpURLConnection conn =
                    (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("POST");
            conn.setRequestProperty(
                    "Content-Type", "application/json");
            conn.setRequestProperty(
                    "Authorization", "Bearer " + apiKey);
            conn.setDoOutput(true);
            conn.setConnectTimeout(30000);
            conn.setReadTimeout(60000);

            OutputStream os = conn.getOutputStream();
            os.write(body.getBytes("UTF-8"));
            os.close();

            int code = conn.getResponseCode();
            if (code != 200) {
                Scanner sc = new Scanner(
                        conn.getErrorStream());
                StringBuilder err = new StringBuilder();
                while (sc.hasNextLine())
                    err.append(sc.nextLine());
                return "ERROR HTTP " + code
                        + ": " + err.toString()
                        .substring(0,
                                Math.min(100,
                                        err.length()));
            }

            Scanner sc = new Scanner(
                    conn.getInputStream());
            StringBuilder resp = new StringBuilder();
            while (sc.hasNextLine())
                resp.append(sc.nextLine());

            JSONObject json =
                    new JSONObject(resp.toString());
            return json
                    .getJSONArray("choices")
                    .getJSONObject(0)
                    .getJSONObject("message")
                    .getString("content")
                    .trim();

        } catch (Exception e) {
            return "ERROR: " + e.getMessage();
        }
    }

    // ── VLM Save and Reset ───────────────────────────────────────

    private void saveVlmAndReset() {
        if (!hasVlmResults) return;
        try {
            String[] apiNames = {"groq", "pixtral"};
            String apiSafe =
                    apiNames[selectedApiIndex];
            String ts = new SimpleDateFormat(
                    "yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date());
            File dl = getDownloadsFolder();
            String base = "aras_vlm_"
                    + apiSafe + "_" + ts;

            // TXT
            File txt = new File(dl, base + ".txt");
            FileWriter fw = new FileWriter(txt);
            fw.write("ARAS — Cloud VLM Advice"
                    + " Phone Experiment\n");
            String[] apiFullNames = {
                    "Groq (Llama-4-Scout)",
                    "Mistral (Pixtral-12B)"
            };
            fw.write("API: "
                    + apiFullNames[selectedApiIndex]
                    + "\n");
            fw.write("Device: Lenovo Phab2 Pro\n");
            fw.write("Date: " + new Date() + "\n");
            fw.write("Frames tested: "
                    + VLM_FRAMES + " per video\n");
            fw.write("Prompt: " + VLM_PROMPT + "\n\n");
            fw.write("SUMMARY\n");
            fw.write(vlmResultsText.toString());
            fw.write("\nDETAILED FRAME ADVICE\n");

            for (int v = 0;
                 v < vlmResultsJson.length(); v++) {
                JSONObject vr =
                        vlmResultsJson.getJSONObject(v);
                fw.write("\nAPI: "
                        + vr.getString("api")
                        + " | Video: "
                        + vr.getString("video") + "\n");
                fw.write("Avg: "
                        + vr.getDouble("avg_latency_ms")
                        + "ms | FPS: "
                        + vr.getDouble("fps_equiv")
                        + " | Success: "
                        + vr.getDouble("success_rate")
                        + "%\n");
                fw.write("-".repeat(50) + "\n");

                JSONArray frms =
                        vr.getJSONArray("frames");
                for (int f = 0;
                     f < frms.length(); f++) {
                    JSONObject fr =
                            frms.getJSONObject(f);
                    fw.write(String.format(
                            "  Frame %2d | t=%2ds"
                                    + " | %4dms | %s\n",
                            fr.getInt("frame"),
                            fr.getInt("time_s"),
                            fr.getLong("latency_ms"),
                            fr.getString("advice")));
                }
            }
            fw.close();

            // JSON
            File json = new File(dl, base + ".json");
            FileWriter jw = new FileWriter(json);
            JSONObject root = new JSONObject();
            root.put("experiment",
                    "Phone Cloud VLM");
            root.put("api",
                    apiFullNames[selectedApiIndex]);
            root.put("device",
                    "Lenovo Phab2 Pro");
            root.put("prompt",    VLM_PROMPT);
            root.put("max_frames", VLM_FRAMES);
            root.put("timestamp", ts);
            root.put("results",   vlmResultsJson);
            jw.write(root.toString(2));
            jw.close();

            Toast.makeText(this,
                    "Saved: " + base + ".txt\nReset!",
                    Toast.LENGTH_LONG).show();

            vlmResultsText = new StringBuilder();
            vlmResultsJson  = new JSONArray();
            hasVlmResults   = false;
            tvVlmResults.setText("");
            btnVlmSave.setVisibility(View.GONE);
            tvVlmStatus.setText(
                    "✅ Saved! Select next API or video");

        } catch (Exception e) {
            Toast.makeText(this,
                    "Save error: " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }

    // ════════════════════════════════════════════════
// EVENT-DRIVEN ASYNC YOLO + PIXTRAL SECTION
// ════════════════════════════════════════════════

    private static final int EVENT_DET_THRESHOLD = 3;

    private void selectEventModel(int index) {
        selectedEventModelIndex = index;
        updateEventModelButtons();
    }

    private void updateEventModelButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setButtonStyle(btnEventModelV8,
                selectedEventModelIndex == 0, ac, ic, at, it);
        setButtonStyle(btnEventModelV11,
                selectedEventModelIndex == 1, ac, ic, at, it);
        setButtonStyle(btnEventModelV26,
                selectedEventModelIndex == 2, ac, ic, at, it);
        tvEventCurrentModel.setText("Active: "
                + MODEL_NAMES[selectedEventModelIndex]
                + " + Pixtral-12B (event-driven, threshold >"
                + EVENT_DET_THRESHOLD + ")");
    }

    private void checkPermissionAndRunEvent(int videoIndex) {
        if (ContextCompat.checkSelfPermission(this,
                Manifest.permission.READ_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            pendingEventVideoIndex = videoIndex;
            ActivityCompat.requestPermissions(this,
                    new String[]{
                            Manifest.permission.READ_EXTERNAL_STORAGE,
                            Manifest.permission.WRITE_EXTERNAL_STORAGE},
                    PERMISSION_REQUEST_CODE);
        } else {
            runEvent(videoIndex);
        }
    }

    private void runEvent(int videoIndex) {
        // Load model if needed
        if (detector == null
                || !detector.getModelName().equals(
                MODEL_NAMES[selectedEventModelIndex])) {
            try {
                if (detector != null) detector.close();
                detector = new YoloDetector(
                        this,
                        MODEL_FILES[selectedEventModelIndex],
                        MODEL_NAMES[selectedEventModelIndex]);
            } catch (Exception e) {
                tvEventStatus.setText(
                        "❌ Error loading model: "
                                + e.getMessage());
                return;
            }
        }

        File videoFile = findVideoFile(
                VIDEO_NAMES[videoIndex]);
        if (videoFile == null) {
            tvEventStatus.setText("❌ Not found: "
                    + VIDEO_NAMES[videoIndex]);
            return;
        }

        setEventButtonsEnabled(false);
        eventProgressBar.setVisibility(View.VISIBLE);
        new EventDrivenTask(
                videoFile,
                VIDEO_NAMES[videoIndex],
                MODEL_NAMES[selectedEventModelIndex]).execute();
    }

    private class EventDrivenTask
            extends AsyncTask<Void, String, String> {

        private static final int FRAMES_LIMIT = 30;

        private final File   videoFile;
        private final String videoName;
        private final String modelName;

        EventDrivenTask(File f, String vn, String mn) {
            videoFile = f; videoName = vn; modelName = mn;
        }

        @Override
        protected String doInBackground(Void... v) {
            StringBuilder sb = new StringBuilder();
            JSONArray framesArr = new JSONArray();

            try {
                publishProgress(
                        "Extracting frames from "
                                + videoName + "...");
                List<Bitmap> frames =
                        extractFrames(videoFile, FRAMES_LIMIT);
                publishProgress("Extracted "
                        + frames.size()
                        + " frames — starting event-driven run");

                List<Long> yoloLats  = new ArrayList<>();
                List<Long> pixLats   = new ArrayList<>();
                int        pixCalls  = 0;
                int        pixOk     = 0;

                String  pendingAdviceForNextFrame = null;
                long    pendingPixtralLat         = 0;
                boolean prevFrameTriggered        = false;

                for (int i = 0; i < frames.size(); i++) {
                    int    frameNum = i + 1;
                    Bitmap frame    = frames.get(i);

                    // ── YOLO inference ──
                    long yStart =
                            System.currentTimeMillis();
                    List<YoloDetector.Detection> dets =
                            detector.detect(frame);
                    long yLat =
                            System.currentTimeMillis() - yStart;
                    yoloLats.add(yLat);

                    // ── Build detection string ──
                    StringBuilder ds = new StringBuilder();
                    for (YoloDetector.Detection d : dets) {
                        if (ds.length() > 0)
                            ds.append(", ");
                        ds.append(d.label)
                                .append("(")
                                .append(String.format(
                                        "%.2f", d.confidence))
                                .append(")");
                    }

                    int nDets = dets.size();

                    // ── Event trigger check ──
                    boolean triggersPixtral =
                            nDets > EVENT_DET_THRESHOLD
                                    && !prevFrameTriggered
                                    && i < frames.size() - 1;

                    // ── Determine advice for this frame ──
                    String adviceSource;
                    String advice;

                    if (pendingAdviceForNextFrame != null) {
                        advice = pendingAdviceForNextFrame;
                        adviceSource = "PIXTRAL";
                        pixLats.add(pendingPixtralLat);
                        pixOk++;
                        pendingAdviceForNextFrame = null;
                    } else {
                        advice = generateYoloAdvice(dets);
                        adviceSource = "YOLO";
                    }

                    // ── Log frame ──
                    String triggerNote = triggersPixtral
                            ? " [Pixtral triggered! "
                            + nDets + " objs]"
                            : (nDets > EVENT_DET_THRESHOLD
                            && prevFrameTriggered
                            ? " [skipped - prev triggered]"
                            : "");

                    String line = String.format(
                            "  Frame %2d | %4dms"
                                    + " | %d obj | %s | %s%s",
                            frameNum, yLat, nDets,
                            ds.length() > 0
                                    ? ds.toString() : "none",
                            adviceSource.equals("PIXTRAL")
                                    ? "🤖 PIXTRAL: " + advice
                                    : "⚡ YOLO: " + advice,
                            triggerNote);

                    publishProgress(line);
                    sb.append(line).append("\n");

                    // ── Record JSON ──
                    try {
                        JSONObject fo = new JSONObject();
                        fo.put("frame",           frameNum);
                        fo.put("time_s",          i);
                        fo.put("yolo_ms",         yLat);
                        fo.put("n_detections",    nDets);
                        fo.put("detections",      ds.toString());
                        fo.put("advice_source",   adviceSource);
                        fo.put("advice",          advice);
                        fo.put("pixtral_triggered",
                                triggersPixtral);
                        fo.put("prev_triggered",
                                prevFrameTriggered);
                        framesArr.put(fo);
                    } catch (Exception ignored) {}

                    // ── Launch Pixtral if triggered ──
                    if (triggersPixtral) {
                        pixCalls++;
                        final String prompt =
                                buildAsyncPrompt(dets);
                        final String b64 =
                                bitmapToBase64(frame);

                        final long[]   pixLatHolder    = {0};
                        final String[] pixResultHolder = {null};

                        Thread pixThread = new Thread(() -> {
                            long pStart =
                                    System.currentTimeMillis();
                            String result =
                                    callPixtralWithPrompt(
                                            b64, prompt);
                            pixLatHolder[0] =
                                    System.currentTimeMillis()
                                            - pStart;
                            pixResultHolder[0] = result;
                        });
                        pixThread.start();

                        try {
                            pixThread.join(4000);
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                        }

                        if (pixResultHolder[0] != null
                                && !pixResultHolder[0]
                                .startsWith("ERROR")) {
                            pendingAdviceForNextFrame =
                                    pixResultHolder[0];
                            pendingPixtralLat =
                                    pixLatHolder[0];
                            publishProgress(
                                    "  → Pixtral ("
                                            + pixLatHolder[0]
                                            + "ms): "
                                            + pixResultHolder[0]);
                        } else {
                            publishProgress(
                                    "  → Pixtral error: "
                                            + pixResultHolder[0]);
                        }

                        prevFrameTriggered = true;
                    } else {
                        prevFrameTriggered = false;
                    }
                }

                // ── Summary ──
                double yAvg = mean(yoloLats);
                double yStd = std(yoloLats);
                double yFps = yAvg > 0
                        ? 1000.0 / yAvg : 0;
                double pAvg = 0;
                if (!pixLats.isEmpty()) {
                    double pSum = 0;
                    for (long x : pixLats) pSum += x;
                    pAvg = pSum / pixLats.size();
                }

                String summary = String.format(
                        "\nSUMMARY %s + Pixtral"
                                + " (event-driven) | %s:\n"
                                + "  YOLO: Avg=%.1fms"
                                + " StdDev=%.1fms FPS=%.2f\n"
                                + "  Pixtral: %d triggers,"
                                + " %d successful, Avg=%.1fms\n"
                                + "  Trigger threshold: >%d objects\n",
                        modelName, videoName,
                        yAvg, yStd, yFps,
                        pixCalls, pixOk, pAvg,
                        EVENT_DET_THRESHOLD);
                publishProgress(summary.trim());
                sb.append(summary);

                // ── Save JSON ──
                try {
                    JSONObject result = new JSONObject();
                    result.put("experiment",
                            "Event-Driven Async");
                    result.put("model",        modelName);
                    result.put("vlm",          "Pixtral-12B");
                    result.put("video",        videoName);
                    result.put("threshold",    EVENT_DET_THRESHOLD);
                    result.put("n_frames",     frames.size());
                    result.put("yolo_avg_ms",
                            Math.round(yAvg*10)/10.0);
                    result.put("yolo_std_ms",
                            Math.round(yStd*10)/10.0);
                    result.put("yolo_fps",
                            Math.round(yFps*100)/100.0);
                    result.put("pixtral_triggers", pixCalls);
                    result.put("pixtral_ok",       pixOk);
                    result.put("pixtral_avg_ms",
                            Math.round(pAvg*10)/10.0);
                    result.put("frames", framesArr);
                    eventResultsJson.put(result);
                } catch (Exception ignored) {}

                for (Bitmap b : frames) b.recycle();

            } catch (Exception e) {
                sb.append("ERROR: ").append(e.getMessage());
            }
            return sb.toString();
        }

        @Override
        protected void onProgressUpdate(String... v) {
            tvEventStatus.setText(v[0]);
        }

        @Override
        protected void onPostExecute(String result) {
            eventResultsText
                    .append("=== ").append(modelName)
                    .append(" + Pixtral Event-Driven | ")
                    .append(videoName)
                    .append(" ===\n")
                    .append(result).append("\n");
            tvEventResults.setText(
                    eventResultsText.toString());
            eventProgressBar.setVisibility(View.GONE);
            setEventButtonsEnabled(true);
            hasEventResults = true;
            btnEventSave.setVisibility(View.VISIBLE);
            tvEventStatus.setText(
                    "✅ Done — " + modelName
                            + " + Pixtral Event | " + videoName);
        }
    }

    private void saveEventResults() {
        if (!hasEventResults) return;
        try {
            String mn =
                    MODEL_NAMES[selectedEventModelIndex];
            String ms = mn.toLowerCase()
                    .replace(".", "");
            String ts = new SimpleDateFormat(
                    "yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date());
            File dl = getDownloadsFolder();
            String base = "aras_event_"
                    + ms + "_pixtral_" + ts;

            // TXT
            File txt = new File(dl, base + ".txt");
            FileWriter fw = new FileWriter(txt);
            fw.write("ARAS — YOLO + Pixtral"
                    + " Event-Driven Phone Experiment\n");
            fw.write("YOLO Model: " + mn + "\n");
            fw.write("VLM: Pixtral-12B"
                    + " (event-driven, threshold >"
                    + EVENT_DET_THRESHOLD + " objects)\n");
            fw.write("Device: Lenovo Phab2 Pro\n");
            fw.write("Date: " + new Date() + "\n\n");
            fw.write("LEGEND:\n");
            fw.write("  ⚡ YOLO = rule-based advice\n");
            fw.write("  🤖 PIXTRAL = VLM override"
                    + " (next frame after trigger)\n");
            fw.write("  [Pixtral triggered!] = frame"
                    + " exceeded threshold, VLM called\n");
            fw.write("  [skipped] = threshold exceeded"
                    + " but prev frame already triggered\n\n");
            fw.write(eventResultsText.toString());
            fw.close();

            // JSON
            File json = new File(dl, base + ".json");
            FileWriter jw = new FileWriter(json);
            JSONObject root = new JSONObject();
            root.put("experiment",
                    "Phone Event-Driven YOLO + Pixtral");
            root.put("device", "Lenovo Phab2 Pro");
            root.put("threshold", EVENT_DET_THRESHOLD);
            root.put("timestamp", ts);
            root.put("results",   eventResultsJson);
            jw.write(root.toString(2));
            jw.close();

            Toast.makeText(this,
                    "Saved: " + base + ".txt\nReset done!",
                    Toast.LENGTH_LONG).show();

            // ── Reset ──
            eventResultsText = new StringBuilder();
            eventResultsJson  = new JSONArray();
            hasEventResults   = false;
            tvEventResults.setText("");
            btnEventSave.setVisibility(View.GONE);
            tvEventStatus.setText(
                    "✅ Saved! Select next model or video");

        } catch (Exception e) {
            Toast.makeText(this,
                    "Save error: " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }

    private void setEventButtonsEnabled(boolean en) {
        btnEventModelV8.setEnabled(en);
        btnEventModelV11.setEnabled(en);
        btnEventModelV26.setEnabled(en);
        btnEventVideo1.setEnabled(en);
        btnEventVideo2.setEnabled(en);
        btnEventVideo3.setEnabled(en);
    }

    // ════════════════════════════════════════════════════════════
    // SHARED UTILITIES
    // ════════════════════════════════════════════════════════════

    @Override
    public void onRequestPermissionsResult(int requestCode,
                                           String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(
                requestCode, permissions, grantResults);
        if (requestCode == PERMISSION_REQUEST_CODE
                && grantResults.length > 0
                && grantResults[0]
                == PackageManager.PERMISSION_GRANTED) {
            if (pendingVideoIndex >= 0) {
                runVideo(pendingVideoIndex);
                pendingVideoIndex = -1;
            } else if (pendingVlmVideoIndex >= 0) {
                runVlm(pendingVlmVideoIndex);
                pendingVlmVideoIndex = -1;
            } else if (pendingAsyncVideoIndex >= 0) {
            runAsync(pendingAsyncVideoIndex);
            pendingAsyncVideoIndex = -1;
            } else if (pendingEventVideoIndex >= 0) {
            runEvent(pendingEventVideoIndex);
            pendingEventVideoIndex = -1;
        }
        }
    }

    private File findVideoFile(String videoName) {
        String[] dirs = {
                Environment.getExternalStoragePublicDirectory(
                        Environment.DIRECTORY_DOWNLOADS)
                        .getAbsolutePath(),
                Environment.getExternalStorageDirectory()
                        .getAbsolutePath() + "/Download",
                "/sdcard/Download",
                "/sdcard/Downloads",
        };
        for (String dir : dirs) {
            File f = new File(dir, videoName);
            if (f.exists()) return f;
        }
        return null;
    }

    private File getDownloadsFolder() {
        String[] dirs = {
                Environment.getExternalStoragePublicDirectory(
                        Environment.DIRECTORY_DOWNLOADS)
                        .getAbsolutePath(),
                Environment.getExternalStorageDirectory()
                        .getAbsolutePath() + "/Download",
                "/sdcard/Download",
        };
        for (String d : dirs) {
            File f = new File(d);
            if (f.exists() && f.canWrite()) return f;
        }
        return Environment.getExternalStoragePublicDirectory(
                Environment.DIRECTORY_DOWNLOADS);
    }

    /**
     * Extract frames at 1fps.
     * maxFrames = -1 means extract all frames.
     * maxFrames > 0 means extract at most that many.
     */
    private List<Bitmap> extractFrames(File videoFile, int maxFrames)
            throws Exception {

        // Derive frames folder name from video filename
        // e.g. "video1_newyork.mp4" -> "video1_newyork"
        String videoName = videoFile.getName()
                .replace(".mp4", "");

        // Look for frames folder in same directory as video
        File framesDir = new File(
                videoFile.getParentFile(), videoName);

        if (!framesDir.exists() || !framesDir.isDirectory()) {
            throw new Exception(
                    "Frames folder not found: "
                            + framesDir.getAbsolutePath()
                            + "\nExtract frames on laptop first using ffmpeg");
        }

        // Get all JPG files sorted by name
        File[] jpgFiles = framesDir.listFiles(
                f -> f.getName().toLowerCase().endsWith(".jpg"));

        if (jpgFiles == null || jpgFiles.length == 0) {
            throw new Exception(
                    "No JPG frames found in: "
                            + framesDir.getAbsolutePath());
        }

        // Sort by filename (frame_001, frame_002 etc)
        java.util.Arrays.sort(jpgFiles,
                (a, b) -> a.getName().compareTo(b.getName()));

        List<Bitmap> frames = new ArrayList<>();
        int limit = (maxFrames > 0)
                ? Math.min(maxFrames, jpgFiles.length)
                : jpgFiles.length;

        for (int i = 0; i < limit; i++) {
            Bitmap bmp = android.graphics.BitmapFactory
                    .decodeFile(jpgFiles[i].getAbsolutePath());
            if (bmp != null) {
                frames.add(bmp);
            }
        }

        if (frames.isEmpty()) {
            throw new Exception(
                    "Could not decode any frames from: "
                            + framesDir.getAbsolutePath());
        }

        return frames;
    }

    private String bitmapToBase64(Bitmap bitmap) {
        // Resize to 640x360 for API — reasonable
        // quality without excessive payload
        Bitmap resized =
                Bitmap.createScaledBitmap(
                        bitmap, 640, 360, true);
        ByteArrayOutputStream baos =
                new ByteArrayOutputStream();
        resized.compress(
                Bitmap.CompressFormat.JPEG, 80, baos);
        return Base64.encodeToString(
                baos.toByteArray(), Base64.NO_WRAP);
    }

    private void writeDetailedFrames(
            FileWriter fw, JSONArray results)
            throws Exception {
        for (int v = 0; v < results.length(); v++) {
            JSONObject vr = results.getJSONObject(v);
            fw.write("\nModel: "
                    + vr.getString("model")
                    + " | Video: "
                    + vr.getString("video") + "\n");
            JSONArray runs = vr.getJSONArray("runs");
            for (int r = 0; r < runs.length(); r++) {
                JSONObject run =
                        runs.getJSONObject(r);
                fw.write(String.format(
                        "\n  Run %d | Avg: %.1fms"
                                + " | FPS: %.2f\n",
                        run.getInt("run"),
                        run.getDouble("avg_latency_ms"),
                        run.getDouble("fps_equiv")));
                JSONArray frms =
                        run.getJSONArray("frames");
                for (int f = 0;
                     f < frms.length(); f++) {
                    JSONObject fr =
                            frms.getJSONObject(f);
                    String dets = fr.getString(
                            "detections");
                    String advice = fr.optString(
                            "advice", "");
                    fw.write(String.format(
                            "  Frame %2d | t=%2ds"
                                    + " | %4dms | %d obj"
                                    + " | %s | %s\n",
                            fr.getInt("frame"),
                            fr.getInt("time_s"),
                            fr.getLong("latency_ms"),
                            fr.getInt("n_detections"),
                            dets.isEmpty()
                                    ? "none" : dets,
                            advice));
                }
            }
        }
    }

    private void setButtonStyle(Button btn,
                                boolean active,
                                int activeColor, int inactiveColor,
                                int activeText, int inactiveText) {
        btn.setBackgroundTintList(
                android.content.res.ColorStateList
                        .valueOf(active
                                ? activeColor
                                : inactiveColor));
        btn.setTextColor(
                active ? activeText : inactiveText);
    }

    private void setYoloButtonsEnabled(boolean en) {
        btnModelV8.setEnabled(en);
        btnModelV11.setEnabled(en);
        btnModelV26.setEnabled(en);
        btnVideo1.setEnabled(en);
        btnVideo2.setEnabled(en);
        btnVideo3.setEnabled(en);
    }

    private void setVlmButtonsEnabled(boolean en) {
        btnApiGroq.setEnabled(en);
        btnApiPixtral.setEnabled(en);
        btnVlmVideo1.setEnabled(en);
        btnVlmVideo2.setEnabled(en);
        btnVlmVideo3.setEnabled(en);
    }

    // ── Stats helpers ────────────────────────────────────────────

    private double mean(List<Long> l) {
        if (l.isEmpty()) return 0;
        long s = 0;
        for (long v : l) s += v;
        return (double) s / l.size();
    }
    private double mean2(List<Double> l) {
        if (l.isEmpty()) return 0;
        double s = 0;
        for (double v : l) s += v;
        return s / l.size();
    }
    private double meanInt(List<Integer> l) {
        if (l.isEmpty()) return 0;
        long s = 0;
        for (int v : l) s += v;
        return (double) s / l.size();
    }
    private double std(List<Long> l) {
        if (l.size() < 2) return 0;
        double a = mean(l), s = 0;
        for (long v : l) s += (v-a)*(v-a);
        return Math.sqrt(s / (l.size()-1));
    }
    private double min(List<Long> l) {
        long m = Long.MAX_VALUE;
        for (long v : l) if (v < m) m = v;
        return m;
    }
    private double max(List<Long> l) {
        long m = Long.MIN_VALUE;
        for (long v : l) if (v > m) m = v;
        return m;
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (detector != null) detector.close();
    }
}