package cashfree.risk;

import ml.dmlc.xgboost4j.java.*;
import weka.classifiers.Classifier;
import weka.classifiers.functions.Logistic;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.trees.RandomForest;
import weka.core.*;
import weka.core.SerializationHelper;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.unsupervised.attribute.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

final class ModelTrainer {
	record Results(List<ModelEvaluation.Metrics> metrics, Map<String, double[]> predictions, double[] statisticalRule,
			ModelEvaluation.Metrics ruleMetrics) {
	}

	static Results train(DataSplit split, Path output) throws Exception {
		Path modelDir = Files.createDirectories(output.resolve("models"));
		List<ModelEvaluation.Metrics> metrics = new ArrayList<>();
		Map<String, double[]> preds = new LinkedHashMap<>();
		System.out.println("Training Weka Logistic Regression...");
		FilteredClassifier logistic = wekaPipeline(new Logistic(), true);
		logistic.buildClassifier(split.train());
		SerializationHelper.write(modelDir.resolve("logistic.model").toString(), logistic);
		double[] logisticVal = predict(logistic, split.validation());
		double[] logisticTest = predict(logistic, split.test());
		preds.put("logistic", logisticTest);
		metrics.add(ModelEvaluation.calculate("Logistic Regression", split.test(), logisticTest));

		System.out.println("Training Weka Random Forest...");
		RandomForest forestBase = new RandomForest();
		forestBase.setNumIterations(100);
		forestBase.setMaxDepth(14);
		forestBase.setSeed(42);
		FilteredClassifier forest = wekaPipeline(forestBase, false);
		forest.buildClassifier(split.train());
		SerializationHelper.write(modelDir.resolve("random_forest.model").toString(), forest);
		double[] forestVal = predict(forest, split.validation());
		double[] forestTest = predict(forest, split.test());
		preds.put("random_forest", forestTest);
		metrics.add(ModelEvaluation.calculate("Random Forest", split.test(), forestTest));

		System.out.println("Training XGBoost (native Java API)...");
		XgbFit xgb = fitXgb(split, false, 160);
		xgb.booster.saveModel(modelDir.resolve("xgboost.json").toString());
		double[] xgbVal = xgb.predict(split.validation());
		double[] xgbTest = xgb.predict(split.test());
		preds.put("xgboost", xgbTest);
		metrics.add(ModelEvaluation.calculate("XGBoost", split.test(), xgbTest));
		writeImportance(output.resolve("feature_importance.csv"), xgb.booster, xgb.names);
		xgb.dispose();

		System.out.println("Running device_fraud_count ablation for leakage sensitivity...");
		XgbFit xgbNoDevice = fitXgb(split, true, 100);
		xgbNoDevice.booster.saveModel(modelDir.resolve("xgboost_no_device_fraud_count.json").toString());
		double[] ablationTest = xgbNoDevice.predict(split.test());
		preds.put("xgboost_no_device_fraud_count", ablationTest);
		metrics.add(ModelEvaluation.calculate("XGBoost (without device_fraud_count)", split.test(), ablationTest));
		xgbNoDevice.dispose();

		double[] rule = statisticalRule(split);
		ModelEvaluation.Metrics rm = ModelEvaluation.calculate("Statistical hand rule", split.test(), rule);
		metrics.add(rm);
		ModelEvaluation.writeMetrics(output.resolve("evaluation_metrics.csv"), metrics);
		try (BufferedWriter w = Files.newBufferedWriter(output.resolve("review_thresholds.csv"))) {
			CsvUtil.writeRow(w, "model", "validation_period", "validation_top5_score_cutoff", "note");
			CsvUtil.writeRow(w, "logistic", "month 5", ModelEvaluation.thresholdForCapacity(logisticVal, .05),
					"Reference only; test comparison selects exact top 5% by rank");
			CsvUtil.writeRow(w, "random_forest", "month 5", ModelEvaluation.thresholdForCapacity(forestVal, .05),
					"Reference only; test comparison selects exact top 5% by rank");
			CsvUtil.writeRow(w, "xgboost", "month 5", ModelEvaluation.thresholdForCapacity(xgbVal, .05),
					"Reference only; test comparison selects exact top 5% by rank");
		}
		ModelEvaluation.writePredictions(output.resolve("test_predictions.csv"), split.test(), preds, rule);
		System.out.println("Evaluation metrics:");
		for (var m : metrics)
			System.out.printf("%-39s ROC-AUC %.4f PR-AUC %.4f F1@0.5 %.4f top5 fraud %d/%d (%.2f%%) good reviewed %d%n",
					m.model(), m.rocAuc(), m.prAuc(), m.f1(), m.top5Fraud(), m.positives(), 100 * m.top5Recall(),
					m.top5GoodReviewed());
		return new Results(metrics, preds, rule, rm);
	}

	private static FilteredClassifier wekaPipeline(Classifier base, boolean standardize) throws Exception {
		FilteredClassifier fc = new FilteredClassifier();
		ArrayList<Filter> filters = new ArrayList<>();
		filters.add(new ReplaceMissingValues());
		filters.add(new NominalToBinary());
		if (standardize)
			filters.add(new Standardize());
		MultiFilter mf = new MultiFilter();
		mf.setFilters(filters.toArray(Filter[]::new));
		fc.setFilter(mf);
		fc.setClassifier(base);
		return fc;
	}

	private static double[] predict(Classifier classifier, Instances data) throws Exception {
		double[] scores = new double[data.size()];
		for (int i = 0; i < scores.length; i++)
			scores[i] = classifier.distributionForInstance(data.instance(i))[1];
		return scores;
	}

	private static final class XgbFit {
		final Booster booster;
		final FeatureSchema schema;
		final String[] names;
		final boolean omit;

		XgbFit(Booster b, FeatureSchema s, String[] n, boolean o) {
			booster = b;
			schema = s;
			names = n;
			omit = o;
		}

		double[] predict(Instances rows) throws XGBoostError {
			float[] dense = flatten(BafDataLoader.matrix(rows, schema, omit));
			DMatrix d = new DMatrix(dense, rows.size(), names.length, Float.NaN);
			float[][] p = booster.predict(d);
			double[] out = new double[p.length];
			for (int i = 0; i < p.length; i++)
				out[i] = p[i][0];
			d.dispose();
			return out;
		}

		void dispose() {
			booster.dispose();
		}
	}

	private static XgbFit fitXgb(DataSplit split, boolean omitDevice, int rounds) throws Exception {
		FeatureSchema schema = split.schema();
		float[][] train = BafDataLoader.matrix(split.train(), schema, omitDevice);
		int cols = schema.featureCount() - (omitDevice ? 1 : 0);
		DMatrix dtrain = new DMatrix(flatten(train), train.length, cols, Float.NaN);
		dtrain.setFeatureNames(schema.xgbNames(omitDevice));
		dtrain.setLabel(BafDataLoader.labels(split.train()));
		Map<String, Object> params = new HashMap<>();
		params.put("objective", "binary:logistic");
		params.put("eval_metric", "aucpr");
		params.put("max_depth", 5);
		params.put("eta", 0.08);
		params.put("subsample", 0.85);
		params.put("colsample_bytree", 0.85);
		params.put("min_child_weight", 5);
		params.put("lambda", 2.0);
		params.put("nthread", Math.max(2, Runtime.getRuntime().availableProcessors() - 1));
		params.put("seed", 42);
		params.put("tree_method", "hist");
		Booster b = XGBoost.train(dtrain, params, rounds, new HashMap<>(), null, null);
		dtrain.dispose();
		return new XgbFit(b, schema, schema.xgbNames(omitDevice), omitDevice);
	}

	private static float[] flatten(float[][] matrix) {
		if (matrix.length == 0)
			return new float[0];
		int cols = matrix[0].length;
		float[] out = new float[matrix.length * cols];
		for (int i = 0; i < matrix.length; i++)
			System.arraycopy(matrix[i], 0, out, i * cols, cols);
		return out;
	}

	private static double[] statisticalRule(DataSplit split) {
		FeatureSchema s = split.schema();
		int sim = s.attrIndex.get("name_email_similarity"), prev = s.attrIndex.get("prev_address_months_count"),
				bank = s.attrIndex.get("bank_months_count"), dob = s.attrIndex.get("date_of_birth_distinct_emails_4w");
		double[] simValues = new double[split.train().size()], dobValues = new double[split.train().size()];
		for (int i = 0; i < simValues.length; i++) {
			Instance x = split.train().instance(i);
			simValues[i] = x.isMissing(sim) ? 0.5 : x.value(sim);
			dobValues[i] = x.isMissing(dob) ? 0 : x.value(dob);
		}
		Arrays.sort(simValues);
		Arrays.sort(dobValues);
		double simCut = simValues[(int) (0.05 * (simValues.length - 1))];
		double dobCut = dobValues[(int) (0.95 * (dobValues.length - 1))];
		double[] score = new double[split.test().size()];
		for (int i = 0; i < score.length; i++) {
			Instance x = split.test().instance(i);
			double v = 0;
			if (!x.isMissing(sim) && x.value(sim) <= simCut)
				v += 3;
			if (x.isMissing(prev))
				v += 2;
			if (x.isMissing(bank))
				v += 2;
			if (!x.isMissing(dob) && x.value(dob) >= dobCut)
				v += 1;
			if (!x.isMissing(sim))
				v += 0.01 * (1 - x.value(sim));
			score[i] = v;
		}
		return score;
	}

	private static void writeImportance(Path path, Booster booster, String[] names) throws Exception {
		Map<String, Double> score = booster.getScore(names, "gain");
		List<Map.Entry<String, Double>> sorted = new ArrayList<>(score.entrySet());
		sorted.sort(Map.Entry.<String, Double>comparingByValue().reversed());
		try (BufferedWriter w = Files.newBufferedWriter(path)) {
			CsvUtil.writeRow(w, "feature", "xgboost_gain");
			for (var e : sorted)
				CsvUtil.writeRow(w, e.getKey(), e.getValue());
		}
	}
}
