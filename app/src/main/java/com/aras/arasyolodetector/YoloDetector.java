package com.aras.arasyolodetector;

import android.content.Context;
import android.graphics.Bitmap;
import org.tensorflow.lite.Interpreter;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public class YoloDetector {

    private static final int   INPUT_SIZE  = 320;
    private static final int   NUM_CLASSES = 80;
    private static final float CONF_THRESH = 0.40f;
    private static final float NMS_IOU_THRESH = 0.45f;

    private static final String[] CLASS_NAMES = {
            "person","bicycle","car","motorcycle","airplane","bus","train","truck",
            "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
            "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
            "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
            "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
            "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
            "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
            "donut","cake","chair","couch","potted plant","bed","dining table","toilet",
            "tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
            "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
            "hair drier","toothbrush"
    };

    private static final Set<Integer> RELEVANT_IDS =
            new HashSet<>(Arrays.asList(
                    0, 1, 2, 3, 5, 6, 7, 9, 11, 16
            ));

    public static class Detection {
        public String label;
        public float  confidence;
        public float  x, y, w, h; // bbox in 0-1 range

        Detection(String label, float confidence,
                  float x, float y, float w, float h) {
            this.label      = label;
            this.confidence = confidence;
            this.x = x; this.y = y;
            this.w = w; this.h = h;
        }
    }

    private enum OutputFormat { ANCHOR_GRID, DETECTION_LIST }

    private Interpreter  interpreter;
    private String       modelName;
    private OutputFormat outputFormat;
    private int dim1, dim2;

    public YoloDetector(Context context, String modelFileName,
                        String modelName) throws IOException {
        this.modelName = modelName;
        MappedByteBuffer model = loadModelFile(context, modelFileName);
        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(4);
        interpreter = new Interpreter(model, options);

        int[] outShape = interpreter.getOutputTensor(0).shape();
        dim1 = outShape[1];
        dim2 = outShape[2];
        outputFormat = (dim2 == 6)
                ? OutputFormat.DETECTION_LIST
                : OutputFormat.ANCHOR_GRID;
    }

    private MappedByteBuffer loadModelFile(Context context,
                                           String fileName) throws IOException {
        android.content.res.AssetFileDescriptor afd =
                context.getAssets().openFd(fileName);
        FileInputStream fis =
                new FileInputStream(afd.getFileDescriptor());
        FileChannel fc = fis.getChannel();
        return fc.map(FileChannel.MapMode.READ_ONLY,
                afd.getStartOffset(),
                afd.getDeclaredLength());
    }

    public String getModelName()   { return modelName; }
    public String getOutputShape() {
        return "[1," + dim1 + "," + dim2 + "]";
    }

    public List<Detection> detect(Bitmap bitmap) {
        Bitmap resized = Bitmap.createScaledBitmap(
                bitmap, INPUT_SIZE, INPUT_SIZE, true);

        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(
                1 * INPUT_SIZE * INPUT_SIZE * 3 * 4);
        inputBuffer.order(ByteOrder.nativeOrder());
        inputBuffer.rewind();

        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        resized.getPixels(pixels, 0, INPUT_SIZE,
                0, 0, INPUT_SIZE, INPUT_SIZE);
        for (int pixel : pixels) {
            inputBuffer.putFloat(
                    ((pixel >> 16) & 0xFF) / 255.0f);
            inputBuffer.putFloat(
                    ((pixel >> 8)  & 0xFF) / 255.0f);
            inputBuffer.putFloat(
                    (pixel         & 0xFF) / 255.0f);
        }

        float[][][] output = new float[1][dim1][dim2];
        interpreter.run(inputBuffer, output);

        List<Detection> detections;
        if (outputFormat == OutputFormat.DETECTION_LIST) {
            detections = parseDetectionList(output);
            // YOLO26n is NMS-free by design — no NMS needed
        } else {
            detections = parseAnchorGrid(output);
            // YOLOv8n / YOLO11n need NMS
            detections = applyNMS(detections);
        }

        // Sort by confidence descending
        Collections.sort(detections,
                new Comparator<Detection>() {
                    @Override
                    public int compare(Detection a, Detection b) {
                        return Float.compare(
                                b.confidence, a.confidence);
                    }
                });

        return detections;
    }

    /**
     * Parse YOLO26n output: [1, 300, 6]
     * [x_center, y_center, w, h, confidence, class_id]
     */
    private List<Detection> parseDetectionList(
            float[][][] output) {
        List<Detection> detections = new ArrayList<>();
        for (int i = 0; i < output[0].length; i++) {
            float x    = output[0][i][0];
            float y    = output[0][i][1];
            float w    = output[0][i][2];
            float h    = output[0][i][3];
            float conf = output[0][i][4];
            int   cls  = (int) output[0][i][5];
            if (conf >= CONF_THRESH
                    && cls >= 0 && cls < NUM_CLASSES
                    && RELEVANT_IDS.contains(cls)) {
                detections.add(new Detection(
                        CLASS_NAMES[cls], conf, x, y, w, h));
            }
        }
        return detections;
    }

    /**
     * Parse YOLOv8n / YOLO11n output: [1, 84, num_anchors]
     * Rows 0-3: bbox (cx, cy, w, h normalized)
     * Rows 4-83: class scores
     */
    private List<Detection> parseAnchorGrid(
            float[][][] output) {
        List<Detection> detections = new ArrayList<>();
        int numAnchors = output[0][0].length;
        for (int a = 0; a < numAnchors; a++) {
            float maxScore = 0f;
            int   bestCls  = -1;
            for (int c = 0; c < NUM_CLASSES; c++) {
                float score = output[0][4 + c][a];
                if (score > maxScore) {
                    maxScore = score;
                    bestCls  = c;
                }
            }
            if (maxScore >= CONF_THRESH
                    && bestCls >= 0
                    && RELEVANT_IDS.contains(bestCls)) {
                float cx = output[0][0][a] / INPUT_SIZE;
                float cy = output[0][1][a] / INPUT_SIZE;
                float w  = output[0][2][a] / INPUT_SIZE;
                float h  = output[0][3][a] / INPUT_SIZE;
                detections.add(new Detection(
                        CLASS_NAMES[bestCls], maxScore,
                        cx, cy, w, h));
            }
        }
        return detections;
    }

    /**
     * Non-Maximum Suppression.
     * Removes overlapping boxes of the same class,
     * keeping only the highest confidence one.
     */
    private List<Detection> applyNMS(List<Detection> dets) {
        // Sort by confidence descending
        Collections.sort(dets,
                new Comparator<Detection>() {
                    @Override
                    public int compare(Detection a, Detection b) {
                        return Float.compare(
                                b.confidence, a.confidence);
                    }
                });

        List<Detection> result  = new ArrayList<>();
        boolean[]       removed = new boolean[dets.size()];

        for (int i = 0; i < dets.size(); i++) {
            if (removed[i]) continue;
            result.add(dets.get(i));
            for (int j = i + 1; j < dets.size(); j++) {
                if (removed[j]) continue;
                // Only suppress same class
                if (!dets.get(i).label.equals(
                        dets.get(j).label)) continue;
                float iou = computeIoU(
                        dets.get(i), dets.get(j));
                if (iou > NMS_IOU_THRESH) {
                    removed[j] = true;
                }
            }
        }
        return result;
    }

    /**
     * Compute Intersection over Union between two detections.
     * Boxes are in (cx, cy, w, h) format normalized 0-1.
     */
    private float computeIoU(Detection a, Detection b) {
        // Convert cx,cy,w,h to x1,y1,x2,y2
        float ax1 = a.x - a.w / 2f;
        float ay1 = a.y - a.h / 2f;
        float ax2 = a.x + a.w / 2f;
        float ay2 = a.y + a.h / 2f;

        float bx1 = b.x - b.w / 2f;
        float by1 = b.y - b.h / 2f;
        float bx2 = b.x + b.w / 2f;
        float by2 = b.y + b.h / 2f;

        float interX1 = Math.max(ax1, bx1);
        float interY1 = Math.max(ay1, by1);
        float interX2 = Math.min(ax2, bx2);
        float interY2 = Math.min(ay2, by2);

        float interW = Math.max(0f, interX2 - interX1);
        float interH = Math.max(0f, interY2 - interY1);
        float intersection = interW * interH;

        float areaA = a.w * a.h;
        float areaB = b.w * b.h;
        float union = areaA + areaB - intersection;

        return union <= 0f ? 0f : intersection / union;
    }

    private int getClassIndex(String label) {
        for (int i = 0; i < CLASS_NAMES.length; i++) {
            if (CLASS_NAMES[i].equals(label)) return i;
        }
        return -1;
    }

    public void close() {
        if (interpreter != null) interpreter.close();
    }
}