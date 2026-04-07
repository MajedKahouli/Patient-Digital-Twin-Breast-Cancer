.PHONY: help preprocess features lincs outcome gate simulate validate protocol paper_tables all

help:
	@echo "Available targets:"
	@echo "  preprocess"
	@echo "  features"
	@echo "  lincs"
	@echo "  outcome"
	@echo "  gate"
	@echo "  simulate"
	@echo "  validate"
	@echo "  protocol"
	@echo "  paper_tables"
	@echo "  all"

preprocess:
	python scripts/01b_parse_clinical_from_family_soft.py
	python scripts/01c_build_patients_table.py
	python scripts/02b_build_gene_symbol_expr_from_genelevel.py
	python scripts/02_compute_hallmark_ssgsea.py
	python scripts/02c_build_theta_p_patient_state.py
	python scripts/02d_clean_theta_p_for_dt.py

features:
	python scripts/05_enrich_theta_p_features.py
	python scripts/05b_add_cellular_tissue_signatures.py
	python scripts/08_freeze_pdt_tables.py

lincs:
	python scripts/15_lincs_parse_siginfo.py
	python scripts/16_lincs_compute_delta_theta_hallmark.py

outcome:
	python scripts/18_train_eval_theta_prime_outcome_model.py

gate:
	python scripts/20_dt_patient_gate_train_and_score.py

simulate:
	python scripts/17_dt_simulate_theta_prime_and_rank_drugs.py

validate:
	python scripts/20_validation_topk_enrichment.py
	python scripts/15_validation_observed_rank_auc.py
	python scripts/19_validate_observed_drug_counterfactual.py

protocol:
	python scripts/16_validation_protocol_set_enrichment.py

paper_tables:
	python scripts/17_validation_paper_ready_table.py

all: preprocess features lincs outcome gate simulate validate protocol paper_tables