package cashfree.risk;

import weka.core.Instances;

record DataSplit(FeatureSchema schema, Instances train, Instances validation, Instances test, long trainPopulation,
		long validationPopulation, long testPopulation) {
}
