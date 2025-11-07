import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np
from src.omiverse.analysis import orchestrate_analysis, run_mofa, run_diablo, run_jive, run_onpls, run_causal_inference


@patch('src.omiverse.analysis.run_mofa')
def test_orchestrate_analysis_mofa(mock_run_mofa):
    config = {}
    orchestrate_analysis('mofa', config)
    mock_run_mofa.assert_called_once_with(config)


@patch('src.omiverse.analysis.run_diablo')
def test_orchestrate_analysis_diablo(mock_run_diablo):
    config = {}
    orchestrate_analysis('diablo', config)
    mock_run_diablo.assert_called_once_with(config)


@patch('src.omiverse.analysis.run_jive')
def test_orchestrate_analysis_jive(mock_run_jive):
    config = {}
    orchestrate_analysis('jive', config)
    mock_run_jive.assert_called_once_with(config)


@patch('src.omiverse.analysis.run_onpls')
def test_orchestrate_analysis_onpls(mock_run_onpls):
    config = {}
    orchestrate_analysis('onpls', config)
    mock_run_onpls.assert_called_once_with(config)


@patch('src.omiverse.analysis.run_causal_inference')
def test_orchestrate_analysis_causal_inference(mock_run_causal):
    config = {}
    orchestrate_analysis('dowhy_causal_inference', config)
    mock_run_causal.assert_called_once_with(config)


def test_orchestrate_analysis_unknown():
    config = {}
    with pytest.raises(ValueError, match="Unknown analysis method"):
        orchestrate_analysis('unknown_method', config)


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_mofa_success(mock_logger, mock_graph_db):
    # Mock GraphDB
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Mock query results
    mock_db_instance.query.side_effect = [
        [{'s.patient_id': 'P1', 'f.id': 'g1', 'r.value': 1.0}],
        [{'s.patient_id': 'P2', 'f.id': 'g1', 'r.value': 2.0}]
    ]

    config = {
        'analysis': {
            'mofa': {
                'omics_types': ['rna_seq'],
                'num_factors': 2
            }
        }
    }

    with patch('mofapy2.models.mofa_model') as mock_model_class:
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model
        mock_model.get_factors.return_value = np.random.rand(10, 2)

        run_mofa(config)

        mock_graph_db.assert_called_once()
        mock_db_instance.connect.assert_called_once()
        mock_db_instance.close.assert_called_once()
        mock_model.save.assert_called_once_with("results/mofa_model.hdf5")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_mofa_no_data(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance
    mock_db_instance.query.return_value = []

    config = {
        'analysis': {
            'mofa': {
                'omics_types': ['rna_seq'],
                'num_factors': 2
            }
        }
    }

    run_mofa(config)

    mock_logger.error.assert_called_with("No data found for MOFA analysis")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_diablo_success(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Mock query results with labels
    mock_db_instance.query.return_value = [
        {'s.patient_id': 'P1', 'f.id': 'g1', 'r.value': 1.0, 'c.value': 'case'},
        {'s.patient_id': 'P2', 'f.id': 'g1', 'r.value': 2.0, 'c.value': 'control'}
    ]

    config = {
        'analysis': {
            'diablo': {
                'omics_types': ['rna_seq'],
                'target_variable': 'disease_status',
                'num_components': 2
            }
        }
    }

    with patch('rpy2.robjects.pandas2ri') as mock_pandas2ri, \
         patch('rpy2.robjects.globalenv') as mock_globalenv:

        mock_pandas2ri.activate.return_value = None
        mock_pandas2ri.py2rpy.return_value = MagicMock()
        mock_run_diablo = MagicMock()
        mock_globalenv.__getitem__.return_value = mock_run_diablo

        run_diablo(config)

        mock_graph_db.assert_called_once()
        mock_db_instance.connect.assert_called_once()
        mock_db_instance.close.assert_called_once()


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_diablo_no_data(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance
    mock_db_instance.query.return_value = []

    config = {
        'analysis': {
            'diablo': {
                'omics_types': ['rna_seq'],
                'target_variable': 'disease_status'
            }
        }
    }

    run_diablo(config)

    mock_logger.error.assert_called_with("Insufficient data or labels for DIABLO analysis")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_jive_success(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Mock query results for two omics types
    mock_db_instance.query.side_effect = [
        [{'s.patient_id': 'P1', 'f.id': 'g1', 'r.value': 1.0}],
        [{'s.patient_id': 'P1', 'f.id': 'p1', 'r.value': 2.0}]
    ]

    config = {
        'analysis': {
            'jive': {
                'omics_types': ['rna_seq', 'proteomics']
            }
        }
    }

    with patch('scjive.JIVE') as mock_jive_class:
        mock_jive = MagicMock()
        mock_jive_class.return_value = mock_jive

        run_jive(config)

        mock_jive_class.assert_called_once()
        mock_jive.fit.assert_called_once()
        mock_jive.save.assert_called_once_with("results/jive_result.pkl")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_jive_insufficient_omics(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance
    mock_db_instance.query.return_value = [{'s.patient_id': 'P1', 'f.id': 'g1', 'r.value': 1.0}]

    config = {
        'analysis': {
            'jive': {
                'omics_types': ['rna_seq']  # Only one omics type
            }
        }
    }

    run_jive(config)

    mock_logger.error.assert_called_with("JIVE requires at least two omics types")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_onpls_success(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Mock query results for two omics types
    mock_db_instance.query.side_effect = [
        [{'s.patient_id': 'P1', 'f.id': 'g1', 'r.value': 1.0}],
        [{'s.patient_id': 'P1', 'f.id': 'p1', 'r.value': 2.0}]
    ]

    config = {
        'analysis': {
            'onpls': {
                'omics_types': ['rna_seq', 'proteomics'],
                'num_components': [2, 2, 2]
            }
        }
    }

    with patch('onpls.ONPLS') as mock_onpls_class:
        mock_onpls = MagicMock()
        mock_onpls_class.return_value = mock_onpls

        run_onpls(config)

        mock_onpls_class.assert_called_once_with([2, 2, 2])
        mock_onpls.fit.assert_called_once()
        mock_onpls.save.assert_called_once_with("results/onpls_result.pkl")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_onpls_insufficient_omics(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance
    mock_db_instance.query.return_value = [{'s.patient_id': 'P1', 'f.id': 'g1', 'r.value': 1.0}]

    config = {
        'analysis': {
            'onpls': {
                'omics_types': ['rna_seq']
            }
        }
    }

    run_onpls(config)

    mock_logger.error.assert_called_with("ONPLS requires at least two omics types")


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_causal_inference_success(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Mock query results
    mock_db_instance.query.return_value = [
        {
            's.patient_id': 'P1',
            'treatment': 1,
            'outcome': 0.8,
            'confounders': [0.5, 0.3]
        }
    ]

    config = {
        'analysis': {
            'causal_inference': {
                'treatment': 'treatment_var',
                'outcome': 'outcome_var',
                'confounders': ['conf1', 'conf2']
            }
        }
    }

    with patch('dowhy.CausalModel') as mock_causal_model:
        mock_model = MagicMock()
        mock_causal_model.return_value = mock_model
        mock_estimand = MagicMock()
        mock_model.identify_effect.return_value = mock_estimand
        mock_estimate = MagicMock()
        mock_model.estimate_effect.return_value = mock_estimate

        run_causal_inference(config)

        mock_causal_model.assert_called_once()
        mock_model.identify_effect.assert_called_once()
        mock_model.estimate_effect.assert_called_once()


@patch('src.omiverse.analysis.GraphDB')
@patch('src.omiverse.analysis.logger')
def test_run_causal_inference_no_data(mock_logger, mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance
    mock_db_instance.query.return_value = []

    config = {
        'analysis': {
            'causal_inference': {
                'treatment': 'treatment_var',
                'outcome': 'outcome_var',
                'confounders': ['conf1']
            }
        }
    }

    run_causal_inference(config)

    mock_logger.error.assert_called_with("No data found for causal inference")