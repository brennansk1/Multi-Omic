import pandas as pd
import numpy as np
from src.omiverse.logger import logger
from src.omiverse.graph_db import GraphDB
from src.omiverse.data_ingestion import provenance_tracker
import os
import asyncio
from functools import lru_cache
import hashlib
import datetime

@lru_cache(maxsize=32)
def _get_data_matrix_cache_key(omics: str, config_hash: str) -> str:
    """Generate a cache key for data matrix queries."""
    return f"{omics}_{config_hash}"

async def _load_data_matrix_cached(db: GraphDB, omics: str, config: dict) -> pd.DataFrame:
    """Load and cache data matrix for a specific omics type."""
    # Create a hash of relevant config parts for caching
    config_str = f"{config.get('analysis', {}).get('mofa', {})}"
    config_hash = hashlib.md5(config_str.encode()).hexdigest()
    cache_key = _get_data_matrix_cache_key(omics, config_hash)

    # Check if already cached in db cache (using our new cache)
    query = f"""
    MATCH (s:Sample)-[r:MEASURED_VALUE]->(f)
    WHERE s.omics_type = '{omics}'
    RETURN s.patient_id, f.id, r.value
    """
    results = db.query(query, use_cache=True)
    df = pd.DataFrame(results)
    if not df.empty:
        pivot_df = df.pivot(index='s.patient_id', columns='f.id', values='r.value').fillna(0)
        return pivot_df
    return pd.DataFrame()

async def orchestrate_analysis(analysis_name: str, config: dict):
    """
    Orchestrate multi-omics analysis with FAIR provenance tracking.
    """
    try:
        logger.info(f"Orchestrating analysis: {analysis_name}")

        # Create analysis provenance record
        analysis_provenance_id = provenance_tracker.create_provenance_record(
            Path("."),  # Analysis doesn't have a specific file
            "analysis",
            "system"  # System-generated analysis
        )

        provenance_tracker.add_transformation(analysis_provenance_id, 'analysis_orchestration', {
            'analysis_name': analysis_name,
            'config': config
        })

        # Dispatch to specific analysis methods
        if analysis_name == "mofa":
            await run_mofa(config, analysis_provenance_id)
        elif analysis_name == "diablo":
            await run_diablo(config, analysis_provenance_id)
        elif analysis_name == "jive":
            await run_jive(config, analysis_provenance_id)
        elif analysis_name == "onpls":
            await run_onpls(config, analysis_provenance_id)
        elif analysis_name == "dowhy_causal_inference":
            await run_causal_inference(config, analysis_provenance_id)
        else:
            logger.error(f"Unknown analysis method: {analysis_name}")
            raise ValueError(f"Unknown analysis method: {analysis_name}")
    except Exception as e:
        logger.error(f"Error orchestrating analysis {analysis_name}: {e}")
        raise ValueError(f"Analysis orchestration failed: {str(e)}. Please check configuration and dependencies.")


async def run_mofa(config: dict, provenance_id: str = None):
    """
    Run MOFA (Multi-Omics Factor Analysis) using mofapy2 with FAIR provenance tracking.
    """
    logger.info("Starting MOFA analysis...")
    try:
        import mofapy2

        # Query data from Neo4j
        try:
            db = GraphDB()
            db.connect()

            # Assume config has analysis parameters
            analysis_config = config.get('analysis', {}).get('mofa', {})
            omics_types = analysis_config.get('omics_types', ['rna_seq', 'proteomics', 'metabolomics'])
            num_factors = analysis_config.get('num_factors', 10)

            # Record analysis parameters in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'mofa_analysis', {
                    'omics_types': omics_types,
                    'num_factors': num_factors,
                    'method': 'mofapy2'
                })

            # Fetch data for each omics type (optimized with caching)
            data_matrices = {}
            for omics in omics_types:
                pivot_df = await _load_data_matrix_cached(db, omics, config)
                if not pivot_df.empty:
                    data_matrices[omics] = pivot_df.values

            if not data_matrices:
                logger.error("No data found for MOFA analysis")
                return

            # Create MOFA model
            model = mofapy2.models.mofa_model()
            model.set_data_options(scale_groups=False, scale_views=False)
            for view, data in data_matrices.items():
                model.set_data_matrix(data, views_names=[view], groups_names=['group1'])

            model.set_model_options(factors=num_factors, spikeslab_weights=True, ard_weights=True)
            model.set_train_options(iter=100, convergence_mode="fast", startELBO=1, freqELBO=1, dropR2=0.001, gpu_mode=False, verbose=False, seed=1)

            model.build()
            model.run()
            model.save("results/mofa_model.hdf5")

            # Save factors to file and optionally to Neo4j
            factors = model.get_factors()
            np.save("results/mofa_factors.npy", factors)

            # Record results in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'mofa_results', {
                    'model_file': 'results/mofa_model.hdf5',
                    'factors_file': 'results/mofa_factors.npy',
                    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
                })

            logger.info("MOFA analysis completed successfully with FAIR provenance tracking")
        except Exception as e:
            logger.error(f"Error in MOFA analysis: {e}")
            raise ValueError(f"MOFA analysis failed: {str(e)}. Please check data availability and MOFA dependencies.")
    except Exception as e:
        logger.error(f"Error in MOFA analysis: {e}")
        raise
    finally:
        db.close()


async def run_diablo(config: dict, provenance_id: str = None):
    """
    Run DIABLO (Data Integration Analysis for Biomarker discovery using Latent cOmponents) using rpy2 and mixOmics with FAIR provenance tracking.
    """
    logger.info("Starting DIABLO analysis...")
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import pandas2ri
        pandas2ri.activate()

        # Query data from Neo4j
        try:
            db = GraphDB()
            db.connect()

            # Assume config has analysis parameters
            analysis_config = config.get('analysis', {}).get('diablo', {})
            omics_types = analysis_config.get('omics_types', ['rna_seq', 'proteomics', 'metabolomics'])
            target_variable = analysis_config.get('target_variable', 'disease_status')
            num_components = analysis_config.get('num_components', 2)

            # Record analysis parameters in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'diablo_analysis', {
                    'omics_types': omics_types,
                    'target_variable': target_variable,
                    'num_components': num_components,
                    'method': 'mixOmics'
                })

            # Fetch data and labels (optimized with caching)
            data_matrices = {}
            labels = None
            for omics in omics_types:
                pivot_df = await _load_data_matrix_cached(db, omics, config)
                if not pivot_df.empty:
                    data_matrices[omics] = pivot_df
                    # For labels, we need a separate query since it's not cached in the matrix function
                    label_query = f"""
                    MATCH (s:Sample)-[:HAS_CONDITION]->(c:Condition {{name: '{target_variable}'}})
                    WHERE s.omics_type = '{omics}'
                    RETURN s.patient_id, c.value as label
                    """
                    label_results = db.query(label_query, use_cache=True)
                    if label_results and labels is None:
                        label_df = pd.DataFrame(label_results)
                        labels = label_df.set_index('s.patient_id')['label']

            if not data_matrices or labels is None:
                logger.error("Insufficient data or labels for DIABLO analysis")
                return

            # Convert to R objects
            r_data = {}
            for name, df in data_matrices.items():
                r_data[name] = pandas2ri.py2rpy(df)

            r_labels = pandas2ri.py2rpy(labels)

            # Run DIABLO in R
            ro.r('''
            library(mixOmics)
            run_diablo <- function(data_list, labels, ncomp) {
                X <- data_list
                Y <- labels
                design <- matrix(0.1, ncol=length(X), nrow=length(X))
                diag(design) <- 0
                result <- block.splsda(X=X, Y=Y, ncomp=ncomp, design=design)
                return(result)
            }
            ''')

            run_diablo_r = ro.globalenv['run_diablo']
            result = run_diablo_r(r_data, r_labels, num_components)

            # Save results
            ro.r(f'saveRDS(result, "results/diablo_result.rds")')

            # Record results in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'diablo_results', {
                    'results_file': 'results/diablo_result.rds',
                    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
                })

            logger.info("DIABLO analysis completed successfully with FAIR provenance tracking")
        except Exception as e:
            logger.error(f"Error in DIABLO analysis: {e}")
            raise ValueError(f"DIABLO analysis failed: {str(e)}. Please check R environment and mixOmics installation.")
    except Exception as e:
        logger.error(f"Error in DIABLO analysis: {e}")
        raise
    finally:
        db.close()


async def run_jive(config: dict, provenance_id: str = None):
    """
    Run JIVE (Joint and Individual Variation Explained) using scJIVE with FAIR provenance tracking.
    """
    logger.info("Starting JIVE analysis...")
    try:
        from scjive import JIVE

        # Query data from Neo4j
        try:
            db = GraphDB()
            db.connect()

            # Assume config has analysis parameters
            analysis_config = config.get('analysis', {}).get('jive', {})
            omics_types = analysis_config.get('omics_types', ['rna_seq', 'proteomics'])

            # Record analysis parameters in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'jive_analysis', {
                    'omics_types': omics_types,
                    'method': 'scJIVE'
                })

            # Fetch data for each omics type (optimized with caching)
            data_matrices = {}
            for omics in omics_types:
                pivot_df = await _load_data_matrix_cached(db, omics, config)
                if not pivot_df.empty:
                    data_matrices[omics] = pivot_df.values

            if len(data_matrices) < 2:
                logger.error("JIVE requires at least two omics types")
                return

            # Run JIVE
            jive = JIVE(data_matrices)
            jive.fit()

            # Save results
            jive.save("results/jive_result.pkl")

            # Record results in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'jive_results', {
                    'results_file': 'results/jive_result.pkl',
                    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
                })

            logger.info("JIVE analysis completed successfully with FAIR provenance tracking")
        except Exception as e:
            logger.error(f"Error in JIVE analysis: {e}")
            raise ValueError(f"JIVE analysis failed: {str(e)}. Please check data availability and scJIVE installation.")
    except Exception as e:
        logger.error(f"Error in JIVE analysis: {e}")
        raise
    finally:
        db.close()


async def run_onpls(config: dict, provenance_id: str = None):
    """
    Run ONPLS (Orthogonal Projections to Latent Structures) using OnPLS with FAIR provenance tracking.
    """
    logger.info("Starting ONPLS analysis...")
    try:
        from onpls import ONPLS

        # Query data from Neo4j
        try:
            db = GraphDB()
            db.connect()

            # Assume config has analysis parameters
            analysis_config = config.get('analysis', {}).get('onpls', {})
            omics_types = analysis_config.get('omics_types', ['rna_seq', 'proteomics'])
            num_components = analysis_config.get('num_components', [2, 2, 2])

            # Record analysis parameters in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'onpls_analysis', {
                    'omics_types': omics_types,
                    'num_components': num_components,
                    'method': 'OnPLS'
                })

            # Fetch data for each omics type (optimized with caching)
            data_matrices = {}
            for omics in omics_types:
                pivot_df = await _load_data_matrix_cached(db, omics, config)
                if not pivot_df.empty:
                    data_matrices[omics] = pivot_df.values

            if len(data_matrices) < 2:
                logger.error("ONPLS requires at least two omics types")
                return

            # Run ONPLS
            X_data = list(data_matrices.values())
            onpls = ONPLS(num_components)
            onpls.fit(X_data)

            # Save results
            onpls.save("results/onpls_result.pkl")

            # Record results in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'onpls_results', {
                    'results_file': 'results/onpls_result.pkl',
                    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
                })

            logger.info("ONPLS analysis completed successfully with FAIR provenance tracking")
        except Exception as e:
            logger.error(f"Error in ONPLS analysis: {e}")
            raise ValueError(f"ONPLS analysis failed: {str(e)}. Please check data availability and OnPLS installation.")
    except Exception as e:
        logger.error(f"Error in ONPLS analysis: {e}")
        raise
    finally:
        db.close()

async def run_causal_inference(config: dict, provenance_id: str = None):
    """
    Run causal inference using DoWhy with FAIR provenance tracking.
    """
    logger.info("Starting causal inference with DoWhy...")
    try:
        from dowhy import CausalModel
        import dowhy.datasets

        # Query data from Neo4j
        try:
            db = GraphDB()
            db.connect()

            # Assume config has analysis parameters
            analysis_config = config.get('analysis', {}).get('causal_inference', {})
            treatment = analysis_config.get('treatment', 'treatment_var')
            outcome = analysis_config.get('outcome', 'outcome_var')
            confounders = analysis_config.get('confounders', ['confounder1', 'confounder2'])

            # Record analysis parameters in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'causal_inference_analysis', {
                    'treatment': treatment,
                    'outcome': outcome,
                    'confounders': confounders,
                    'method': 'DoWhy'
                })

            # Fetch data (optimized with caching)
            query = f"""
            MATCH (s:Sample)
            OPTIONAL MATCH (s)-[:HAS_CONDITION]->(t:Condition {{name: '{treatment}'}})
            OPTIONAL MATCH (s)-[:HAS_CONDITION]->(o:Condition {{name: '{outcome}'}})
            OPTIONAL MATCH (s)-[:HAS_CONDITION]->(c:Condition)
            WHERE c.name IN {confounders}
            RETURN s.patient_id, t.value as treatment, o.value as outcome, collect(c.value) as confounders
            """
            results = db.query(query, use_cache=True)
            df = pd.DataFrame(results)

            if df.empty:
                logger.error("No data found for causal inference")
                return

            # Prepare data for DoWhy
            data = df[['treatment', 'outcome'] + confounders].copy()
            data = data.dropna()

            # Define causal model
            model = CausalModel(
                data=data,
                treatment=treatment,
                outcome=outcome,
                common_causes=confounders
            )

            # Identify effect
            identified_estimand = model.identify_effect()

            # Estimate effect
            estimate = model.estimate_effect(identified_estimand, method_name="backdoor.linear_regression")

            # Save results
            with open("results/causal_inference_results.txt", "w") as f:
                f.write(str(estimate))

            # Record results in provenance
            if provenance_id:
                provenance_tracker.add_transformation(provenance_id, 'causal_inference_results', {
                    'results_file': 'results/causal_inference_results.txt',
                    'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
                })

            logger.info("Causal inference completed successfully with FAIR provenance tracking")
        except Exception as e:
            logger.error(f"Error in causal inference: {e}")
            raise ValueError(f"Causal inference failed: {str(e)}. Please check data availability and DoWhy installation.")
    except Exception as e:
        logger.error(f"Error in causal inference: {e}")
        raise
    finally:
        db.close()