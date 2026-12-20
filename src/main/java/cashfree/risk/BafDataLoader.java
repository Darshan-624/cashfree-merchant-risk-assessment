package cashfree.risk;

import weka.core.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

final class BafDataLoader {
    static DataSplit load(Path baseCsv, int trainSampleLimit, long seed) throws IOException {
        String[] header;
        ArrayList<String[]> reservoir = new ArrayList<>(trainSampleLimit);
        long seen = 0, trainPop = 0, valPop = 0, testPop = 0;
        Random random = new Random(seed);
        try (BufferedReader r = CsvUtil.reader(baseCsv)) {
            header = CsvUtil.parse(r.readLine());
            Map<String, Integer> map = new HashMap<>();
            for (int i = 0; i < header.length; i++) map.put(header[i], i);
            int mi = map.get("month");
            String line;
            while ((line = r.readLine()) != null) {
                String[] row = CsvUtil.parse(line);
                int month = parseInt(row, mi, -1);
                if (month >= 0 && month <= 4) {
                    trainPop++; seen++;
                    if (reservoir.size() < trainSampleLimit) reservoir.add(row);
                    else {
                        long j = nextLong(random, seen);
                        if (j < trainSampleLimit) reservoir.set((int) j, row);
                    }
                } else if (month == 5) valPop++;
                else if (month >= 6) testPop++;
            }
        }
        if (reservoir.isEmpty()) throw new IOException("No training rows found for months 0-4");
        FeatureSchema schema = new FeatureSchema(header, reservoir);
        Instances train = schema.newInstances("BAF_train_month_0_4_sample", reservoir.size());
        for (String[] row : reservoir) train.add(schema.toWeka(row, train));
        reservoir.clear(); reservoir.trimToSize();

        Instances validation = schema.newInstances("BAF_validation_month_5", (int) Math.min(valPop, Integer.MAX_VALUE));
        Instances test = schema.newInstances("BAF_test_month_6_plus", (int) Math.min(testPop, Integer.MAX_VALUE));
        try (BufferedReader r = CsvUtil.reader(baseCsv)) {
            r.readLine();
            String line;
            while ((line = r.readLine()) != null) {
                String[] row = CsvUtil.parse(line);
                int month = parseInt(row, schema.idx("month"), -1);
                if (month == 5) validation.add(schema.toWeka(row, validation));
                else if (month >= 6) test.add(schema.toWeka(row, test));
            }
        }
        System.out.printf("Model split: sampled train %,d / population %,d; validation %,d; test %,d%n",
                train.size(), trainPop, validation.size(), test.size());
        System.out.println("Expanded feature count for XGBoost: " + schema.featureCount());
        return new DataSplit(schema, train, validation, test, trainPop, valPop, testPop);
    }

    static float[][] matrix(Instances instances, FeatureSchema schema, boolean omitDeviceFraudCount) {
        float[][] data = new float[instances.size()][];
        for (int i = 0; i < data.length; i++) data[i] = schema.toXgb(instances.instance(i), omitDeviceFraudCount);
        return data;
    }
    static float[] labels(Instances instances) {
        float[] y = new float[instances.size()];
        for (int i = 0; i < y.length; i++) y[i] = (float) instances.instance(i).classValue();
        return y;
    }
    private static int parseInt(String[] row, int index, int def) {
        try { return Integer.parseInt(row[index].trim()); } catch (RuntimeException e) { return def; }
    }
    private static long nextLong(Random rng, long bound) {
        long r = rng.nextLong() >>> 1, m = bound - 1;
        if ((bound & m) == 0L) return r & m;
        long u = r;
        while (u + m - (r = u % bound) < 0L) u = rng.nextLong() >>> 1;
        return r;
    }
}
