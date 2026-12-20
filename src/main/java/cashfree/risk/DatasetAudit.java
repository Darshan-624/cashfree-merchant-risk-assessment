package cashfree.risk;

import java.io.*;
import java.nio.file.*;
import java.util.*;

final class DatasetAudit {
	record Result(String file, long rows, long positives, long negatives, long blanks, int columns, String stats) {
	}

	private static final Set<String> CATEGORICAL = Set.of("payment_type", "employment_status", "housing_status",
			"source", "device_os");
	private static final List<String> SELECTED_STATS = List.of("income", "name_email_similarity",
			"prev_address_months_count", "current_address_months_count", "days_since_request", "credit_risk_score",
			"proposed_credit_limit", "velocity_6h", "velocity_24h", "velocity_4w", "device_fraud_count",
			"bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w", "intended_balcon_amount");

	static List<Result> audit(Path directory, Path output) throws IOException {
		List<Path> files;
		try (var paths = Files.list(directory)) {
			files = paths.filter(p -> p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".csv"))
					.sorted(Comparator.comparing(Path::toString, String.CASE_INSENSITIVE_ORDER)).toList();
		}
		ArrayList<Result> results = new ArrayList<>();
		try (BufferedWriter w = Files.newBufferedWriter(output);
				BufferedWriter detailed = Files.newBufferedWriter(output.resolveSibling("column_statistics.csv"))) {
			CsvUtil.writeRow(w, "file", "rows", "fraud_bool_1", "fraud_bool_0", "fraud_rate", "blank_cells", "columns",
					"selected_numeric_statistics");
			CsvUtil.writeRow(detailed, "file", "column", "type", "nonblank_count", "blank_count",
					"missing_sentinel_count", "min", "mean", "sample_sd", "max", "unique_categories",
					"most_frequent_category", "most_frequent_count");
			for (Path file : files) {
				Result r = auditOne(file, detailed);
				results.add(r);
				CsvUtil.writeRow(w, r.file, r.rows, r.positives, r.negatives,
						r.rows == 0 ? 0 : (double) r.positives / r.rows, r.blanks, r.columns, r.stats);
				System.out.printf("Audited %-14s rows %,d fraud %,d (%.4f%%), blanks %,d%n", r.file, r.rows,
						r.positives, 100.0 * r.positives / Math.max(1, r.rows), r.blanks);
			}
		}
		return results;
	}

	private static Result auditOne(Path path, BufferedWriter detailed) throws IOException {
		long rows = 0, pos = 0, neg = 0, blanks = 0;
		Map<String, Acc> nums = new LinkedHashMap<>();
		Map<String, Map<String, Long>> cats = new LinkedHashMap<>();
		Map<String, Long> categoryMissing = new HashMap<>();
		String[] header;
		try (BufferedReader reader = CsvUtil.reader(path)) {
			String first = reader.readLine();
			if (first == null)
				throw new IOException("Empty CSV: " + path);
			header = CsvUtil.parse(first);
			Map<String, Integer> idx = new HashMap<>();
			for (int i = 0; i < header.length; i++)
				idx.put(header[i], i);
			for (String c : header) {
				if (CATEGORICAL.contains(c))
					cats.put(c, new HashMap<>());
				else
					nums.put(c, new Acc());
			}
			String line;
			while ((line = reader.readLine()) != null) {
				String[] values = CsvUtil.parse(line);
				rows++;
				int label = parseInt(values, idx.getOrDefault("fraud_bool", -1), 0);
				if (label == 1)
					pos++;
				else
					neg++;
				for (int i = 0; i < header.length; i++) {
					String value = i < values.length ? values[i].trim() : "";
					if (value.isEmpty()) {
						blanks++;
						if (nums.containsKey(header[i]))
							nums.get(header[i]).missing++;
						else if (cats.containsKey(header[i]))
							categoryMissing.merge(header[i], 1L, Long::sum);
						continue;
					}
					String name = header[i];
					if (cats.containsKey(name))
						cats.get(name).merge(value, 1L, Long::sum);
					else {
						try {
							double x = Double.parseDouble(value);
							nums.get(name).add(x);
							if (FeatureSchema.isSentinelMissing(name, x))
								nums.get(name).sentinelMissing++;
						} catch (NumberFormatException ignored) {
							cats.computeIfAbsent(name, k -> new HashMap<>()).merge(value, 1L, Long::sum);
						}
					}
				}
			}
		}
		StringBuilder stats = new StringBuilder();
		for (var e : nums.entrySet()) {
			Acc a = e.getValue();
			CsvUtil.writeRow(detailed, path.getFileName(), e.getKey(), "numeric", a.count, a.missing, a.sentinelMissing,
					a.count == 0 ? "" : fmt(a.min), a.count == 0 ? "" : fmt(a.mean()), a.count < 2 ? "" : fmt(a.sd()),
					a.count == 0 ? "" : fmt(a.max), "", "", "");
		}
		for (var e : cats.entrySet()) {
			var top = e.getValue().entrySet().stream().max(Map.Entry.comparingByValue()).orElse(null);
			CsvUtil.writeRow(detailed, path.getFileName(), e.getKey(), "categorical",
					e.getValue().values().stream().mapToLong(Long::longValue).sum(),
					categoryMissing.getOrDefault(e.getKey(), 0L), 0, "", "", "", "", e.getValue().size(),
					top == null ? "" : top.getKey(), top == null ? 0 : top.getValue());
		}
		for (String name : SELECTED_STATS) {
			Acc a = nums.get(name);
			if (a == null || a.count == 0)
				continue;
			if (!stats.isEmpty())
				stats.append("; ");
			stats.append(name).append("[n=").append(a.count).append(",missing=").append(a.missing)
					.append(",missing_sentinel=").append(a.sentinelMissing).append(",min=").append(fmt(a.min))
					.append(",mean=").append(fmt(a.mean())).append(",sd=").append(fmt(a.sd())).append(",max=")
					.append(fmt(a.max)).append(']');
		}
		for (var e : cats.entrySet()) {
			if (!stats.isEmpty())
				stats.append("; ");
			stats.append(e.getKey()).append("_levels=").append(e.getValue().size());
		}
		return new Result(path.getFileName().toString(), rows, pos, neg, blanks, header.length, stats.toString());
	}

	private static String fmt(double x) {
		return String.format(Locale.ROOT, "%.5f", x);
	}

	private static int parseInt(String[] x, int i, int d) {
		try {
			return Integer.parseInt(x[i]);
		} catch (Exception e) {
			return d;
		}
	}

	private static final class Acc {
		long count, missing, minusOne, sentinelMissing;
		double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY, mean, m2;

		void add(double x) {
			if (x == -1.0)
				minusOne++;
			count++;
			min = Math.min(min, x);
			max = Math.max(max, x);
			double delta = x - mean;
			mean += delta / count;
			m2 += delta * (x - mean);
		}

		double mean() {
			return mean;
		}

		double sd() {
			return count < 2 ? 0 : Math.sqrt(m2 / (count - 1));
		}
	}
}
