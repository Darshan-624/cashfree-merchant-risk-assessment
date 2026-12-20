package cashfree.risk;

import java.util.*;

/** Separate policy/rules prototype. It is intentionally not trained on BAF. */
final class MerchantRiskScorer {
	record Merchant(String id, String industry, boolean prohibited, boolean restricted, boolean higherRiskSector,
			boolean identityVerified, boolean businessVerified, boolean ownersVerified, boolean bankAccountVerified,
			boolean bankNameMatch, boolean documentsCurrent, boolean websiteLive, boolean offeringMatches,
			boolean termsVisible, boolean refundPolicyVisible, boolean contactVisible, boolean fulfilmentVisible,
			boolean adverseMediaHit, boolean pepOrSanctionsHit, boolean ownershipComplex, double expectedMonthlyVolume,
			double expectedAov, int deliveryDays, boolean crossBorder) {
	}

	record Assessment(String id, String industry, int score, String route, boolean policyHold, String reasons,
			String analystAction) {
	}

	static Assessment score(Merchant m) {
		ArrayList<String> reasons = new ArrayList<>();
		int score = 0;
		boolean hold = m.prohibited;
		if (m.prohibited)
			reasons.add("Published prohibited-category match: policy decision required");
		if (m.restricted) {
			score += 25;
			reasons.add("Restricted sector: specialist risk approval");
		} else if (m.higherRiskSector) {
			score += 12;
			reasons.add("Higher-risk sector: enhanced due diligence");
		}
		if (!m.identityVerified) {
			score += 18;
			reasons.add("Identity/KYC not verified");
		}
		if (!m.businessVerified) {
			score += 18;
			reasons.add("Business/KYB not verified");
		}
		if (!m.ownersVerified) {
			score += 14;
			reasons.add("Beneficial owners/controlling persons not verified");
		}
		if (!m.bankAccountVerified) {
			score += 12;
			reasons.add("Settlement bank account not verified");
		}
		if (!m.bankNameMatch) {
			score += 10;
			reasons.add("Settlement beneficiary name mismatch");
		}
		if (!m.documentsCurrent) {
			score += 8;
			reasons.add("Required evidence missing, unclear or expired");
		}
		if (!m.websiteLive) {
			score += 8;
			reasons.add("Website/app unavailable for review");
		}
		if (!m.offeringMatches) {
			score += 18;
			reasons.add("Public offering does not match declared business");
		}
		if (!m.termsVisible) {
			score += 4;
			reasons.add("Terms and conditions not visible");
		}
		if (!m.refundPolicyVisible) {
			score += 4;
			reasons.add("Refund/cancellation policy not visible");
		}
		if (!m.contactVisible) {
			score += 4;
			reasons.add("Working customer contact not visible");
		}
		if (!m.fulfilmentVisible) {
			score += 6;
			reasons.add("Delivery/fulfilment terms unclear");
		}
		if (m.adverseMediaHit) {
			score += 15;
			reasons.add("Adverse-media match needs identity/context review");
		}
		if (m.pepOrSanctionsHit) {
			score += 20;
			reasons.add("PEP/sanctions screening hit: compliance resolution required");
		}
		if (m.ownershipComplex) {
			score += 8;
			reasons.add("Complex or layered ownership: trace control/beneficial owners");
		}
		if (m.deliveryDays > 30) {
			score += 6;
			reasons.add("Long fulfilment window increases refund/exposure risk");
		}
		if (m.expectedAov > 100_000) {
			score += 5;
			reasons.add("High expected average order value: substantiate profile");
		}
		if (m.expectedMonthlyVolume > 5_000_000) {
			score += 5;
			reasons.add("High expected monthly volume: substantiate forecast and controls");
		}
		if (m.crossBorder) {
			score += 5;
			reasons.add("Cross-border activity: verify geography, purpose and applicable permissions");
		}
		score = Math.min(score, 100);
		String route, action;
		if (hold) {
			route = "POLICY_HOLD";
			action = "Pause onboarding; confirm category under current policy and route to policy owner.";
		} else if (m.pepOrSanctionsHit) {
			route = "COMPLIANCE_REVIEW";
			action = "Do not auto-decline from a screening hit alone; resolve identity, list match and disposition with compliance.";
		} else if (m.restricted) {
			route = "SPECIALIST_APPROVAL";
			action = "Hold activation pending required risk-team approval and any sector-specific evidence.";
		} else if (score >= 40) {
			route = "ENHANCED_DUE_DILIGENCE";
			action = "Request missing evidence, resolve mismatches, and complete enhanced review before activation.";
		} else if (score >= 20) {
			route = "ANALYST_REVIEW";
			action = "Review the listed reason codes and substantiate the expected payment profile.";
		} else {
			route = "STANDARD_REVIEW";
			action = "Continue normal verification; keep the declared profile as the monitoring baseline.";
		}
		if (reasons.isEmpty())
			reasons.add("No configured risk flags; normal verification still applies");
		return new Assessment(m.id, m.industry, score, route, hold, String.join("; ", reasons), action);
	}

	static List<Merchant> syntheticExamples() {
		return List.of(
				new Merchant("SYN-001", "software services", false, false, false, true, true, true, true, true, true,
						true, true, true, true, true, true, false, false, false, 250000, 1800, 2, false),
				new Merchant("SYN-002", "online retail", false, false, false, true, true, false, true, false, false,
						true, true, true, false, true, false, false, false, false, 900000, 16000, 20, false),
				new Merchant("SYN-003", "online gaming", false, true, true, true, true, true, true, true, true, true,
						true, true, true, true, true, false, false, true, 7000000, 3500, 1, true),
				new Merchant("SYN-004", "alcohol sales", true, false, true, true, true, true, true, true, true, true,
						true, true, true, true, true, false, false, false, 500000, 5000, 3, false),
				new Merchant("SYN-005", "financial services", false, false, true, true, true, true, true, true, true,
						true, true, true, true, true, true, true, true, true, 4000000, 75000, 15, true));
	}
}
