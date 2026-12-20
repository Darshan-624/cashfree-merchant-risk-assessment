package cashfree.risk;

import java.io.*;
import java.nio.file.*;
import java.util.*;

public final class RiskAssessmentApp {
	public static void main(String[] args) throws Exception {
		if (args.length > 0 && "--report-only".equals(args[0])) {
			Path reportRoot = Path.of(args.length > 1 ? args[1] : ".").toAbsolutePath().normalize();
			writeReportFromOutputs(reportRoot);
			return;
		}
		Path root = Path.of(args.length > 0 ? args[0] : ".").toAbsolutePath().normalize();
		Path datasetDir = root.resolve("Bank_Fraud");
		Path base = datasetDir.resolve("Base.csv");
		Path output = Files.createDirectories(root.resolve("outputs"));
		if (!Files.isRegularFile(base))
			throw new FileNotFoundException("Missing Feedzai Base.csv at " + base);
		System.out.println("Java runtime: " + System.getProperty("java.version"));
		System.out.println("Workspace: " + root);
		List<DatasetAudit.Result> audit = DatasetAudit.audit(datasetDir, output.resolve("dataset_audit.csv"));
		DatasetAudit.Result baseAudit = audit.stream().filter(a -> a.file().equalsIgnoreCase("Base.csv")).findFirst()
				.orElseThrow();
		writeSyntheticMerchantAssessments(output.resolve("merchant_sample_assessments.csv"));
		DataSplit split = BafDataLoader.load(base, 180_000, 42L);
		ModelTrainer.Results results = ModelTrainer.train(split, output);
		writeRunMetadata(output.resolve("run_metadata.csv"), baseAudit, split);
		Files.createDirectories(output.resolve("pdf-font-cache"));
		System.setProperty("pdfbox.fontcache", output.resolve("pdf-font-cache").toString());
		ReportWriter.write(root.resolve("Cashfree_Merchant_Risk_Assessment_Report.pdf"), baseAudit, results.metrics(),
				readTopFeatures(output.resolve("feature_importance.csv"), 2), split.train().size(),
				split.validation().size(), split.test().size());
		System.out
				.println("Completed. One-page report: " + root.resolve("Cashfree_Merchant_Risk_Assessment_Report.pdf"));
		System.out.println(
				"Audits, model metrics, feature importance, predictions, synthetic merchant examples, and serialized models: "
						+ output);
	}

	private static void writeSyntheticMerchantAssessments(Path out) throws IOException {
		try (BufferedWriter w = Files.newBufferedWriter(out)) {
			CsvUtil.writeRow(w, "data_source", "merchant_id", "industry", "risk_score_0_100", "recommended_route",
					"policy_hold", "reason_codes", "analyst_action");
			for (MerchantRiskScorer.Merchant m : MerchantRiskScorer.syntheticExamples()) {
				MerchantRiskScorer.Assessment a = MerchantRiskScorer.score(m);
				CsvUtil.writeRow(w, "SYNTHETIC", a.id(), a.industry(), a.score(), a.route(), a.policyHold(),
						a.reasons(), a.analystAction());
			}
		}
	}

	private static void writeRunMetadata(Path out, DatasetAudit.Result base, DataSplit split) throws IOException {
		try (BufferedWriter w = Files.newBufferedWriter(out)) {
			CsvUtil.writeRow(w, "base_rows", "base_columns", "base_fraud_labels", "train_window_population",
					"train_sample", "validation_rows", "test_rows", "xgboost_features", "split");
			CsvUtil.writeRow(w, base.rows(), base.columns(), base.positives(), split.trainPopulation(),
					split.train().size(), split.validation().size(), split.test().size(), split.schema().featureCount(),
					"train month 0-4; validation month 5; test months 6-7");
		}
	}

	private static void writeReportFromOutputs(Path root) throws Exception {
		Path out = root.resolve("outputs");
		DatasetAudit.Result base = null;
		try (BufferedReader r = CsvUtil.reader(out.resolve("dataset_audit.csv"))) {
			r.readLine();
			String line;
			while ((line = r.readLine()) != null) {
				String[] c = CsvUtil.parse(line);
				if (c[0].equalsIgnoreCase("Base.csv")) {
					base = new DatasetAudit.Result(c[0], Long.parseLong(c[1]), Long.parseLong(c[2]),
							Long.parseLong(c[3]), Long.parseLong(c[5]), Integer.parseInt(c[6]), c[7]);
					break;
				}
			}
		}
		if (base == null)
			throw new FileNotFoundException("outputs/dataset_audit.csv missing Base.csv result");
		ArrayList<ModelEvaluation.Metrics> rows = new ArrayList<>();
		try (BufferedReader r = CsvUtil.reader(out.resolve("evaluation_metrics.csv"))) {
			r.readLine();
			String line;
			while ((line = r.readLine()) != null) {
				String[] c = CsvUtil.parse(line);
				rows.add(new ModelEvaluation.Metrics(c[0], Integer.parseInt(c[1]), Integer.parseInt(c[2]),
						Double.parseDouble(c[3]), Double.parseDouble(c[4]), Double.parseDouble(c[5]),
						Double.parseDouble(c[6]), Double.parseDouble(c[7]), Double.parseDouble(c[8]),
						Integer.parseInt(c[9]), Integer.parseInt(c[10]), Integer.parseInt(c[11]),
						Double.parseDouble(c[12]), Double.parseDouble(c[13]), Double.parseDouble(c[14])));
			}
		}
		int train = 180_000, validation = 119_323, test = rows.getFirst().n();
		Path metadata = out.resolve("run_metadata.csv");
		if (Files.exists(metadata))
			try (BufferedReader r = CsvUtil.reader(metadata)) {
				r.readLine();
				String[] m = CsvUtil.parse(r.readLine());
				train = Integer.parseInt(m[4]);
				validation = Integer.parseInt(m[5]);
				test = Integer.parseInt(m[6]);
			}
		Files.createDirectories(out.resolve("pdf-font-cache"));
		System.setProperty("pdfbox.fontcache", out.resolve("pdf-font-cache").toString());
		ReportWriter.write(root.resolve("Cashfree_Merchant_Risk_Assessment_Report.pdf"), base, rows,
				readTopFeatures(out.resolve("feature_importance.csv"), 2), train, validation, test);
		System.out.println("Regenerated one-page PDF from saved Java execution outputs.");
	}

	private static String readTopFeatures(Path file, int n) throws IOException {
		ArrayList<String> top = new ArrayList<>();
		try (BufferedReader r = CsvUtil.reader(file)) {
			r.readLine();
			String line;
			while ((line = r.readLine()) != null && top.size() < n) {
				String[] c = CsvUtil.parse(line);
				top.add(c[0]);
			}
		}
		return String.join(", ", top);
	}
}
