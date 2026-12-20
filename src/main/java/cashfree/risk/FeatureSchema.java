package cashfree.risk;

import weka.core.*;
import java.util.*;

final class FeatureSchema {
	static final Set<String> CATEGORICAL = Set.of("payment_type", "employment_status", "housing_status", "source",
			"device_os");
	static final Set<String> SENTINEL_MISSING = Set.of("prev_address_months_count", "current_address_months_count",
			"bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w", "intended_balcon_amount");
	final String[] header;
	final Map<String, Integer> index = new HashMap<>();
	final List<String> featureColumns = new ArrayList<>();
	final List<String> xgbNames = new ArrayList<>();
	final Map<String, Integer> attrIndex = new HashMap<>();
	final Map<String, List<String>> domains = new LinkedHashMap<>();
	final Map<String, Map<String, Integer>> domainIndex = new LinkedHashMap<>();
	final ArrayList<Attribute> attributes = new ArrayList<>();
	final int classIndex;

	FeatureSchema(String[] header, List<String[]> trainRows) {
		this.header = header;
		for (int i = 0; i < header.length; i++)
			index.put(header[i], i);
		for (String c : header) {
			if (c.equals("fraud_bool") || c.equals("month"))
				continue;
			featureColumns.add(c);
			if (CATEGORICAL.contains(c)) {
				TreeSet<String> cats = new TreeSet<>();
				for (String[] row : trainRows)
					if (idx(c) < row.length && !row[idx(c)].isBlank())
						cats.add(row[idx(c)]);
				cats.add("__UNK__");
				List<String> vals = List.copyOf(cats);
				domains.put(c, vals);
				HashMap<String, Integer> di = new HashMap<>();
				for (int k = 0; k < vals.size(); k++)
					di.put(vals.get(k), k);
				domainIndex.put(c, di);
				attributes.add(new Attribute(c, new ArrayList<>(vals)));
				attrIndex.put(c, attributes.size() - 1);
				for (String val : vals)
					xgbNames.add(c + "=" + val);
			} else {
				attributes.add(new Attribute(c));
				attrIndex.put(c, attributes.size() - 1);
				xgbNames.add(c);
				if (SENTINEL_MISSING.contains(c)) {
					attributes.add(new Attribute(c + "_missing_indicator"));
					attrIndex.put(c + "_missing_indicator", attributes.size() - 1);
					xgbNames.add(c + "_missing_indicator");
				}
			}
		}
		ArrayList<String> labels = new ArrayList<>(List.of("0", "1"));
		attributes.add(new Attribute("fraud_bool", labels));
		classIndex = attributes.size() - 1;
	}

	int idx(String name) {
		return index.getOrDefault(name, -1);
	}

	int featureCount() {
		return xgbNames.size();
	}

	Instances newInstances(String relation, int capacity) {
		Instances out = new Instances(relation, attributes, capacity);
		out.setClassIndex(classIndex);
		return out;
	}

	Instance toWeka(String[] row, Instances owner) {
		double[] values = new double[attributes.size()];
		for (String col : featureColumns) {
			int ai = attrIndex.get(col), ci = idx(col);
			String raw = ci < row.length ? row[ci].trim() : "";
			if (CATEGORICAL.contains(col)) {
				if (raw.isEmpty())
					values[ai] = Double.NaN;
				else
					values[ai] = domainIndex.get(col).getOrDefault(raw, domainIndex.get(col).get("__UNK__"));
			} else {
				if (raw.isEmpty()) {
					values[ai] = Double.NaN;
					if (SENTINEL_MISSING.contains(col))
						values[attrIndex.get(col + "_missing_indicator")] = 1;
					continue;
				}
				try {
					double x = Double.parseDouble(raw);
					boolean miss = isSentinelMissing(col, x);
					values[ai] = miss ? Double.NaN : x;
					if (SENTINEL_MISSING.contains(col))
						values[attrIndex.get(col + "_missing_indicator")] = miss ? 1 : 0;
				} catch (RuntimeException e) {
					values[ai] = Double.NaN;
				}
			}
		}
		int target = idx("fraud_bool");
		values[classIndex] = target >= 0 && target < row.length && "1".equals(row[target].trim()) ? 1 : 0;
		DenseInstance instance = new DenseInstance(1.0, values);
		instance.setDataset(owner);
		return instance;
	}

	float[] toXgb(Instance row, boolean omitDeviceFraudCount) {
		int total = featureCount() - (omitDeviceFraudCount ? countDeviceFraudEncoded() : 0);
		float[] out = new float[total];
		int j = 0;
		for (String col : featureColumns) {
			int ai = attrIndex.get(col);
			if (CATEGORICAL.contains(col)) {
				int v = row.isMissing(ai) ? domainIndex.get(col).get("__UNK__") : (int) row.value(ai);
				for (int k = 0; k < domains.get(col).size(); k++) {
					if (omitDeviceFraudCount && col.equals("device_fraud_count"))
						continue;
					out[j++] = k == v ? 1f : 0f;
				}
			} else {
				if (omitDeviceFraudCount && col.equals("device_fraud_count"))
					continue;
				out[j++] = row.isMissing(ai) ? Float.NaN : (float) row.value(ai);
				if (SENTINEL_MISSING.contains(col)) {
					if (!(omitDeviceFraudCount && col.equals("device_fraud_count"))) {
						int indicator = attrIndex.get(col + "_missing_indicator");
						out[j++] = row.isMissing(ai) ? 1f : (float) row.value(indicator);
					}
				}
			}
		}
		return out;
	}

	String[] xgbNames(boolean omitDeviceFraudCount) {
		return Arrays.stream(xgbNames.toArray(String[]::new)).filter(
				n -> !omitDeviceFraudCount || !(n.equals("device_fraud_count") || n.startsWith("device_fraud_count=")))
				.toArray(String[]::new);
	}

	private int countDeviceFraudEncoded() {
		if (!attrIndex.containsKey("device_fraud_count"))
			return 0;
		return CATEGORICAL.contains("device_fraud_count") ? domains.get("device_fraud_count").size() : 1;
	}

	static boolean isSentinelMissing(String column, double value) {
		if (column.equals("intended_balcon_amount"))
			return value < 0;
		return SENTINEL_MISSING.contains(column) && value == -1.0;
	}
}
