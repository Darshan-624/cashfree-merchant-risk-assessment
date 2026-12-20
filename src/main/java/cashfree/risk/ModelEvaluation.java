package cashfree.risk;

import weka.core.Instances;
import java.io.*;
import java.nio.file.*;
import java.util.*;

final class ModelEvaluation {
	record Metrics(String model, int n, int positives, double accuracy, double precision, double recall, double f1,
			double rocAuc, double prAuc, int top5Reviewed, int top5Fraud, int top5GoodReviewed, double top5Precision,
			double top5Recall, double top5CaptureRate) {
	}

	static Metrics calculate(String name, Instances data, double[] scores) {
		int n = scores.length, p = 0, tp = 0, fp = 0, tn = 0, fn = 0;
		boolean[] pred = new boolean[n];
		for (int i = 0; i < n; i++) {
			boolean actual = data.instance(i).classValue() == 1;
			if (actual)
				p++;
			pred[i] = scores[i] >= 0.5;
			if (pred[i] && actual)
				tp++;
			else if (pred[i])
				fp++;
			else if (actual)
				fn++;
			else
				tn++;
		}
		double accuracy = (double) (tp + tn) / Math.max(1, n);
		double precision = div(tp, tp + fp), recall = div(tp, tp + fn);
		double f1 = div(2 * precision * recall, precision + recall);
		double roc = rocAuc(data, scores, p);
		double pr = averagePrecision(data, scores, p);
		int k = Math.max(1, (int) Math.floor(0.05 * n));
		Integer[] order = new Integer[n];
		for (int i = 0; i < n; i++)
			order[i] = i;
		Arrays.sort(order, (a, b) -> {
			int c = Double.compare(scores[b], scores[a]);
			return c != 0 ? c : Integer.compare(a, b);
		});
		int caught = 0;
		for (int r = 0; r < k; r++)
			if (data.instance(order[r]).classValue() == 1)
				caught++;
		return new Metrics(name, n, p, accuracy, precision, recall, f1, roc, pr, k, caught, k - caught, div(caught, k),
				div(caught, p), div(caught, p));
	}

	private static double div(double a, double b) {
		return b == 0 ? 0 : a / b;
	}

	static double rocAuc(Instances data, double[] scores, int positives) {
		int negatives = scores.length - positives;
		if (positives == 0 || negatives == 0)
			return Double.NaN;
		Integer[] order = new Integer[scores.length];
		for (int i = 0; i < order.length; i++)
			order[i] = i;
		Arrays.sort(order, Comparator.comparingDouble(i -> scores[i]));
		double rankSum = 0;
		int i = 0;
		long rank = 1;
		while (i < order.length) {
			int j = i + 1;
			while (j < order.length && scores[order[j]] == scores[order[i]])
				j++;
			double avg = (rank + (rank + j - i - 1)) / 2.0;
			for (int k = i; k < j; k++)
				if (data.instance(order[k]).classValue() == 1)
					rankSum += avg;
			rank += j - i;
			i = j;
		}
		return (rankSum - positives * (positives + 1) / 2.0) / (positives * (double) negatives);
	}

	static double averagePrecision(Instances data, double[] scores, int positives) {
		if (positives == 0)
			return Double.NaN;
		Integer[] order = new Integer[scores.length];
		for (int i = 0; i < order.length; i++)
			order[i] = i;
		Arrays.sort(order, (a, b) -> {
			int c = Double.compare(scores[b], scores[a]);
			return c != 0 ? c : Integer.compare(a, b);
		});
		long hit = 0;
		double sum = 0;
		for (int r = 0; r < order.length; r++)
			if (data.instance(order[r]).classValue() == 1) {
				hit++;
				sum += hit / (double) (r + 1);
			}
		return sum / positives;
	}

	static double thresholdForCapacity(double[] scores, double fraction) {
		double[] copy = scores.clone();
		Arrays.sort(copy);
		int k = Math.max(1, (int) Math.floor(fraction * copy.length));
		return copy[Math.max(0, copy.length - k)];
	}

	static void writeMetrics(Path path, List<Metrics> rows) throws IOException {
		try (BufferedWriter w = Files.newBufferedWriter(path)) {
			CsvUtil.writeRow(w, "model", "test_rows", "fraud_cases", "accuracy_at_0_5", "precision_at_0_5",
					"recall_at_0_5", "f1_at_0_5", "roc_auc", "pr_auc_average_precision", "top5_reviewed",
					"top5_fraud_caught", "top5_good_sent_to_review", "top5_precision", "top5_recall",
					"top5_fraud_capture_rate");
			for (Metrics m : rows)
				CsvUtil.writeRow(w, m.model, m.n, m.positives, m.accuracy, m.precision, m.recall, m.f1, m.rocAuc,
						m.prAuc, m.top5Reviewed, m.top5Fraud, m.top5GoodReviewed, m.top5Precision, m.top5Recall,
						m.top5CaptureRate);
		}
	}

	static void writePredictions(Path path, Instances data, Map<String, double[]> predictions, double[] ruleScore)
			throws IOException {
		int n = data.size(), k = Math.max(1, (int) Math.floor(.05 * n));
		Map<String, Set<Integer>> reviewed = new LinkedHashMap<>();
		for (var e : predictions.entrySet())
			reviewed.put(e.getKey(), top(e.getValue(), k));
		reviewed.put("statistical_rule", top(ruleScore, k));
		try (BufferedWriter w = Files.newBufferedWriter(path)) {
			ArrayList<Object> header = new ArrayList<>(
					List.of("application_row", "fraud_bool", "statistical_rule_score", "statistical_rule_top5_review"));
			for (String name : predictions.keySet()) {
				header.add(name + "_probability");
				header.add(name + "_top5_review");
			}
			CsvUtil.writeRow(w, header.toArray());
			for (int i = 0; i < n; i++) {
				ArrayList<Object> row = new ArrayList<>(List.of(i, data.instance(i).classValue() == 1 ? 1 : 0,
						ruleScore[i], reviewed.get("statistical_rule").contains(i)));
				for (String name : predictions.keySet()) {
					row.add(predictions.get(name)[i]);
					row.add(reviewed.get(name).contains(i));
				}
				CsvUtil.writeRow(w, row.toArray());
			}
		}
	}

	private static Set<Integer> top(double[] scores, int k) {
		Integer[] order = new Integer[scores.length];
		for (int i = 0; i < order.length; i++)
			order[i] = i;
		Arrays.sort(order, (a, b) -> {
			int c = Double.compare(scores[b], scores[a]);
			return c != 0 ? c : Integer.compare(a, b);
		});
		HashSet<Integer> set = new HashSet<>();
		for (int i = 0; i < Math.min(k, order.length); i++)
			set.add(order[i]);
		return set;
	}
}
