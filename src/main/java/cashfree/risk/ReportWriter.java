package cashfree.risk;

import org.apache.pdfbox.pdmodel.*;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.apache.pdfbox.pdmodel.font.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;

final class ReportWriter {
	private static final float NAVY_R = .10f, NAVY_G = .19f, NAVY_B = .32f;

	static void write(Path out, DatasetAudit.Result base, List<ModelEvaluation.Metrics> metrics,
			String featureImportance, int trainSample, int validationN, int testN) throws IOException {
		try (PDDocument doc = new PDDocument()) {
			PDPage page = new PDPage(PDRectangle.LETTER);
			doc.addPage(page);
			PDFont regular = new PDType1Font(Standard14Fonts.FontName.HELVETICA);
			PDFont bold = new PDType1Font(Standard14Fonts.FontName.HELVETICA_BOLD);
			try (PDPageContentStream cs = new PDPageContentStream(doc, page)) {
				float width = page.getMediaBox().getWidth(), margin = 38, y = 756;
				cs.setNonStrokingColor(NAVY_R, NAVY_G, NAVY_B);
				text(cs, bold, 19, margin, y, "Cashfree Merchant Risk Assessment");
				text(cs, regular, 8, margin, y - 15,
						"Java 21 / Maven | BAF proxy experiment + separate Cashfree merchant rule engine");
				cs.setStrokingColor(NAVY_R, NAVY_G, NAVY_B);
				cs.setLineWidth(1.2f);
				cs.moveTo(margin, y - 23);
				cs.lineTo(width - margin, y - 23);
				cs.stroke();
				y -= 38;
				String objective = "Assignment. Prioritise scarce manual review by identifying suspicious applications while limiting analyst workload to 5% of incoming cases. The proxy model supports investigation; it is not an automated merchant approval decision.";
				String importance = "Why onboarding risk matters. KYC/KYB, beneficial ownership, business authenticity, bank beneficiary, website disclosures, sector eligibility and expected payment profile help deter shell or impersonating businesses and set a baseline for later monitoring.";
				String dataset = "Data. Feedzai Bank Account Fraud (BAF) Base.csv: " + base.rows() + " rows, "
						+ base.columns() + " columns, " + base.positives() + " fraud labels ("
						+ pct(base.positives(), base.rows()) + "); " + base.blanks()
						+ " blank cells. Encoded missing values include previous-address "
						+ statSentinel(base.stats(), "prev_address_months_count") + " and intended-amount "
						+ statSentinel(base.stats(), "intended_balcon_amount")
						+ ". Five bias/dynamics variants were also audited. This is account-opening proxy data, not merchant fraud; performance cannot transfer to Cashfree merchants.";
				String methods = "Experiment. Chronological split: training months 0-4 (uniform sample n=" + trainSample
						+ "), validation month 5 (n=" + validationN + "), test months 6-7 (n=" + testN
						+ "). Month is withheld as a feature. Empty cells and documented negative sentinels are imputed with missingness indicators; categorical fields are expanded for XGBoost. Models: Weka Logistic Regression, 100-tree Random Forest and XGBoost (160 rounds). A second XGBoost excludes device_fraud_count, which is constant zero in Base.csv.";
				String capacity = "Review-capacity comparison. Each ranked model and the hand-written statistical score selects exactly floor(5% x test applications), using the same test cases. Reported capture is fraud labels in that queue; good cases sent to review are queue size minus captures. Standard classification metrics use a 0.50 probability threshold; ROC-AUC and PR-AUC (average precision) are threshold-independent.";
				String merchant = "Merchant rules (synthetic demonstration only). Separate score adds transparent points for missing/failed KYC/KYB, owners, bank match, stale documents, website/offering/policy gaps, adverse-media or PEP/sanctions resolution, restricted/high-risk category, complex ownership and exposure signals. Prohibited-category matches are policy holds; restricted sectors require specialist approval. Each sample includes reason codes and an analyst action.";
				String limitations = "Limits. BAF has no merchant website, KYB, chargeback or settlement-loss labels. `device_fraud_count` is constant zero in Base.csv; full/ablated runs are similar and do not establish leakage. Month is excluded; other feature timing needs source verification. XGBoost gain leaders: "
						+ featureImportance + ". Proxy associations are not causal evidence.";
				float colGap = 18, colW = (width - 2 * margin - colGap) / 2, left = margin,
						right = margin + colW + colGap;
				float yL = y, yR = y;
				yL = section(cs, bold, regular, left, yL, colW, "Objective and business context", objective);
				yL = section(cs, bold, regular, left, yL, colW, "Data and limits", dataset);
				yL = section(cs, bold, regular, left, yL, colW, "Method and leakage review", methods);
				yR = section(cs, bold, regular, right, yR, colW, "Capacity and decision measures", capacity);
				yR = section(cs, bold, regular, right, yR, colW, "Merchant-specific rule engine", merchant);
				yR = section(cs, bold, regular, right, yR, colW, "Interpretation", limitations);
				float lower = Math.min(yL, yR) - 2;
				text(cs, bold, 9, margin, lower, "Actual holdout results");
				lower -= 14;
				// Compact result grid: all methods share the same 5% review budget.
				String[] headers = { "Method", "Acc.", "Prec.", "Recall", "F1", "ROC-AUC", "PR-AUC",
						"Fraud caught / 5%", "Good reviewed" };
				float[] widths = { 132, 39, 42, 42, 38, 47, 47, 76, 60 };
				float x = margin;
				cs.setNonStrokingColor(.91f, .94f, .97f);
				cs.addRect(margin, lower - 3, width - 2 * margin, 14);
				cs.fill();
				cs.setNonStrokingColor(NAVY_R, NAVY_G, NAVY_B);
				for (int i = 0; i < headers.length; i++) {
					text(cs, bold, 6.7f, x, lower, headers[i]);
					x += widths[i];
				}
				lower -= 13;
				for (ModelEvaluation.Metrics m : metrics) {
					x = margin;
					String[] vals = { m.model(), pctVal(m.accuracy()), pctVal(m.precision()), pctVal(m.recall()),
							pctVal(m.f1()), num(m.rocAuc()), num(m.prAuc()),
							m.top5Fraud() + " / " + pctVal(m.top5Recall()), Integer.toString(m.top5GoodReviewed()) };
					for (int i = 0; i < vals.length; i++) {
						text(cs, regular, 6.5f, x, lower, clip(vals[i], widths[i], regular, 6.5f));
						x += widths[i];
					}
					lower -= 11;
				}
				lower -= 6;
				text(cs, bold, 8.5f, margin, lower, "Measured result and conclusion");
				lower -= 11;
				ModelEvaluation.Metrics best = metrics.stream().filter(m -> !m.model().equals("Statistical hand rule"))
						.max(Comparator.comparingDouble(ModelEvaluation.Metrics::top5Recall)).orElse(metrics.get(0));
				ModelEvaluation.Metrics rule = metrics.stream().filter(m -> m.model().equals("Statistical hand rule"))
						.findFirst().orElse(metrics.get(metrics.size() - 1));
				String interpretation = "On the same 10,250-case (5%) holdout queue, " + best.model() + " caught "
						+ best.top5Fraud() + " / " + best.positives() + " fraud labels (" + pctVal(best.top5Recall())
						+ ") and sent " + best.top5GoodReviewed()
						+ " non-fraud cases to analysts; the statistical rule caught " + rule.top5Fraud() + " ("
						+ pctVal(rule.top5Recall()) + "). Best-model PR-AUC was " + num(best.prAuc())
						+ ". Conclusion: ML ranking improved this proxy triage; use merchant rules for eligibility/evidence routing and validate thresholds on real, point-in-time merchant outcomes before operational use.";
				lower = writeWrapped(cs, regular, 7.5f, margin, lower, width - 2 * margin, interpretation, 9.1f) - 6;
				String actions = "Analyst output: saved probability/rank per model, shared-capacity review flags, global dataset audit and feature-gain ranking; merchant sample scores are explicitly marked synthetic. Published policy taxonomy and the entity-specific Cashfree checklist take precedence over heuristic points.";
				writeWrapped(cs, regular, 7.5f, margin, lower, width - 2 * margin, actions, 9.1f);
				cs.setStrokingColor(.78f, .82f, .86f);
				cs.setLineWidth(.5f);
				cs.moveTo(margin, 34);
				cs.lineTo(width - margin, 34);
				cs.stroke();
				text(cs, regular, 6.5f, margin, 23,
						"Sources: Cashfree Merchant Onboarding Process guide and Terms (cashfree.com); Feedzai BAF dataset and Jesus et al., NeurIPS 2022. Results generated by this Java project.");
			}
			doc.save(out.toFile());
		}
	}

	private static float section(PDPageContentStream cs, PDFont bold, PDFont regular, float x, float y, float w,
			String heading, String body) throws IOException {
		text(cs, bold, 9, x, y, heading);
		return writeWrapped(cs, regular, 7.4f, x, y - 11, w, body, 9.2f) - 7;
	}

	private static float writeWrapped(PDPageContentStream cs, PDFont font, float size, float x, float y, float max,
			String value, float leading) throws IOException {
		cs.setNonStrokingColor(.15f, .18f, .22f);
		for (String line : wrap(value, font, size, max)) {
			text(cs, font, size, x, y, line);
			y -= leading;
		}
		return y;
	}

	private static List<String> wrap(String value, PDFont font, float size, float max) throws IOException {
		ArrayList<String> lines = new ArrayList<>();
		StringBuilder line = new StringBuilder();
		for (String word : value.split("\\s+")) {
			String test = line.isEmpty() ? word : line + " " + word;
			if (font.getStringWidth(test) / 1000f * size > max && !line.isEmpty()) {
				lines.add(line.toString());
				line.setLength(0);
				line.append(word);
			} else {
				if (!line.isEmpty())
					line.append(' ');
				line.append(word);
			}
		}
		if (!line.isEmpty())
			lines.add(line.toString());
		return lines;
	}

	private static void text(PDPageContentStream cs, PDFont font, float size, float x, float y, String value)
			throws IOException {
		cs.beginText();
		cs.setFont(font, size);
		cs.newLineAtOffset(x, y);
		cs.showText(value);
		cs.endText();
	}

	private static String pct(long a, long b) {
		return String.format(Locale.ROOT, "%.3f%%", 100.0 * a / Math.max(1, b));
	}

	private static String pctVal(double x) {
		return String.format(Locale.ROOT, "%.1f%%", 100 * x);
	}

	private static String num(double x) {
		return String.format(Locale.ROOT, "%.3f", x);
	}

	private static String statSentinel(String stats, String column) {
		int start = stats.indexOf(column + "[");
		if (start < 0)
			return "0";
		int field = stats.indexOf("missing_sentinel=", start);
		if (field < 0)
			return "0";
		int from = field + "missing_sentinel=".length(), to = stats.indexOf(',', from);
		return to < 0 ? stats.substring(from) : stats.substring(from, to);
	}

	private static String clip(String s, float width, PDFont f, float size) throws IOException {
		if (f.getStringWidth(s) / 1000f * size <= width - 2)
			return s;
		while (!s.isEmpty() && f.getStringWidth(s + "...") / 1000f * size > width - 2)
			s = s.substring(0, s.length() - 1);
		return s + "...";
	}
}
