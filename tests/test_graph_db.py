import pytest
from unittest.mock import patch, MagicMock, call
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable
from src.omiverse.graph_db import GraphDB


class TestGraphDBInit:
    def test_init_default(self):
        db = GraphDB()
        assert db.uri == "bolt://localhost:7687"
        assert db.user == "neo4j"
        assert db.password == "password"
        assert db.driver is None

    def test_init_custom(self):
        db = GraphDB(uri="bolt://custom:9999", user="test", password="secret")
        assert db.uri == "bolt://custom:9999"
        assert db.user == "test"
        assert db.password == "secret"

    @patch.dict('os.environ', {
        'NEO4J_URI': 'bolt://env:8888',
        'NEO4J_USER': 'env_user',
        'NEO4J_PASSWORD': 'env_pass'
    })
    def test_init_from_env(self):
        db = GraphDB()
        assert db.uri == "bolt://env:8888"
        assert db.user == "env_user"
        assert db.password == "env_pass"


@patch('src.omiverse.graph_db.GraphDatabase.driver')
@patch('src.omiverse.graph_db.logger')
class TestGraphDBConnection:
    def test_connect_success(self, mock_logger, mock_driver):
        mock_session = MagicMock()
        mock_driver.return_value.session.return_value.__enter__.return_value = mock_session
        mock_session.run.return_value = None

        db = GraphDB()
        db.connect()

        mock_driver.assert_called_once_with("bolt://localhost:7687", auth=("neo4j", "password"))
        mock_session.run.assert_called_once_with("RETURN 1")
        mock_logger.info.assert_called_with("Connected to Neo4j successfully.")
        assert db.driver is not None

    def test_connect_failure(self, mock_logger, mock_driver):
        mock_driver.side_effect = ServiceUnavailable("Connection failed")

        db = GraphDB()
        with pytest.raises(ServiceUnavailable):
            db.connect()

        mock_logger.error.assert_called_with("Failed to connect to Neo4j: Connection failed")
        assert db.driver is None

    def test_close(self, mock_logger, mock_driver):
        db = GraphDB()
        db.driver = MagicMock()
        db.close()

        db.driver.close.assert_called_once()
        mock_logger.info.assert_called_with("Neo4j connection closed.")

    def test_close_no_driver(self, mock_logger, mock_driver):
        db = GraphDB()
        db.close()  # Should not raise error

        mock_driver.assert_not_called()


@patch('src.omiverse.graph_db.logger')
class TestGraphDBPopulateBackbone:
    def test_populate_backbone_schema(self, mock_logger):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        db.driver.session.return_value.__enter__.return_value = mock_session

        data = {
            'genes': [{'id': 'ENSG001', 'name': 'Gene1'}],
            'proteins': [{'id': 'P001', 'name': 'Protein1'}],
            'metabolites': [{'id': 'M001', 'name': 'Metabolite1'}],
            'pathways': [{'id': 'PW001', 'name': 'Pathway1'}],
            'goterms': [{'id': 'GO:001', 'name': 'Term1'}],
            'gene_goterm_rels': [{'gene_id': 'ENSG001', 'goterm_id': 'GO:001'}]
        }

        db.populate_backbone_schema(data)

        # Verify constraints were created
        expected_constraint_calls = [
            call("CREATE CONSTRAINT gene_id IF NOT EXISTS FOR (g:Gene) REQUIRE g.id IS UNIQUE"),
            call("CREATE CONSTRAINT protein_id IF NOT EXISTS FOR (p:Protein) REQUIRE p.id IS UNIQUE"),
            call("CREATE CONSTRAINT metabolite_id IF NOT EXISTS FOR (m:Metabolite) REQUIRE m.id IS UNIQUE"),
            call("CREATE CONSTRAINT pathway_id IF NOT EXISTS FOR (pw:Pathway) REQUIRE pw.id IS UNIQUE"),
            call("CREATE CONSTRAINT goterm_id IF NOT EXISTS FOR (gt:GOTerm) REQUIRE gt.id IS UNIQUE")
        ]
        mock_session.run.assert_has_calls(expected_constraint_calls, any_order=True)

        # Verify nodes were created
        mock_session.run.assert_any_call("MERGE (g:Gene {id: $id, name: $name})", id='ENSG001', name='Gene1')

        # Verify relationships were created
        mock_session.run.assert_any_call("""
            MATCH (g:Gene {id: $gene_id}), (gt:GOTerm {id: $goterm_id})
            MERGE (g)-[:HAS_FUNCTION]->(gt)
        """, gene_id='ENSG001', goterm_id='GO:001')

        mock_logger.info.assert_called_with("Backbone schema populated successfully.")

    @patch('src.omiverse.graph_db.requests.get')
    def test_populate_backbone_go_success(self, mock_get, mock_logger):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        db.driver.session.return_value.__enter__.return_value = mock_session

        # Mock GO API response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'results': [{
                'goId': 'GO:001',
                'goName': 'Test Term',
                'geneProductId': 'ENSG001'
            }]
        }
        mock_get.return_value = mock_response

        db.populate_backbone(['go'])

        mock_get.assert_called_with("https://www.ebi.ac.uk/QuickGO/services/annotation/search?geneProductId=ENSG00000139618&limit=10")
        mock_logger.info.assert_any_call("Gene Ontology data loaded.")

    @patch('src.omiverse.graph_db.requests.get')
    def test_populate_backbone_go_failure(self, mock_get, mock_logger):
        db = GraphDB()
        mock_get.side_effect = Exception("Network error")

        db.populate_backbone(['go'])

        mock_logger.warning.assert_called_with("Failed to load Gene Ontology data: Network error")

    @patch('src.omiverse.graph_db.requests.get')
    def test_populate_backbone_reactome_success(self, mock_get, mock_logger):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        db.driver.session.return_value.__enter__.return_value = mock_session

        # Mock Reactome API response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {'stId': 'R-HSA-001', 'displayName': 'Test Pathway'}
        ]
        mock_get.return_value = mock_response

        db.populate_backbone(['reactome'])

        mock_logger.info.assert_any_call("Reactome pathways loaded.")

    def test_populate_backbone_default_sources(self, mock_logger):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        db.driver.session.return_value.__enter__.return_value = mock_session

        with patch.object(db, 'populate_backbone_schema') as mock_populate:
            db.populate_backbone()

            # Should call populate_backbone_schema with data from both sources
            mock_populate.assert_called_once()
            args = mock_populate.call_args[0][0]
            assert 'genes' in args
            assert 'pathways' in args


class TestGraphDBImportExperimentalData:
    def test_import_experimental_data(self):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        db.driver.session.return_value.__enter__.return_value = mock_session

        patient_id = "P001"
        sample_id = "P001_rna_seq"
        omics_type = "rna_seq"
        data = {"gene1": 1.5, "gene2": 2.3}
        batch_corrected = True

        db.import_experimental_data(patient_id, sample_id, omics_type, data, batch_corrected)

        # Verify Patient node creation
        mock_session.run.assert_any_call("MERGE (p:Patient {id: $id})", id=patient_id)

        # Verify Sample node creation
        mock_session.run.assert_any_call("""
            MERGE (s:Sample {id: $id, patient_id: $patient_id, omics_type: $omics_type, batch_corrected: $batch_corrected})
            MERGE (p:Patient {id: $patient_id})
            MERGE (p)-[:HAS_SAMPLE]->(s)
        """, id=sample_id, patient_id=patient_id, omics_type=omics_type, batch_corrected=batch_corrected)

        # Verify MEASURED_VALUE relationships
        expected_calls = [
            call(f"""
                MATCH (s:Sample {{id: $sample_id}}), (f:Gene {{id: $feature_id}})
                MERGE (s)-[:MEASURED_VALUE {{value: $value}}]->(f)
            """, sample_id=sample_id, feature_id="gene1", value=1.5),
            call(f"""
                MATCH (s:Sample {{id: $sample_id}}), (f:Gene {{id: $feature_id}})
                MERGE (s)-[:MEASURED_VALUE {{value: $value}}]->(f)
            """, sample_id=sample_id, feature_id="gene2", value=2.3)
        ]
        mock_session.run.assert_has_calls(expected_calls, any_order=True)

    def test_get_node_label_mapping(self):
        db = GraphDB()

        assert db._get_node_label("rna_seq") == "Gene"
        assert db._get_node_label("proteomics") == "Protein"
        assert db._get_node_label("metabolomics") == "Metabolite"
        assert db._get_node_label("unknown") == "Feature"


class TestGraphDBQuery:
    def test_query_success(self):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_record = MagicMock()
        mock_record.data.return_value = {"key": "value"}
        mock_result.__iter__.return_value = [mock_record]
        mock_session.run.return_value = mock_result
        db.driver.session.return_value.__enter__.return_value = mock_session

        result = db.query("MATCH (n) RETURN n")

        assert result == [{"key": "value"}]
        mock_session.run.assert_called_with("MATCH (n) RETURN n", {})

    def test_query_with_parameters(self):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.__iter__.return_value = []
        mock_session.run.return_value = mock_result
        db.driver.session.return_value.__enter__.return_value = mock_session

        params = {"id": "test"}
        result = db.query("MATCH (n {id: $id}) RETURN n", params)

        assert result == []
        mock_session.run.assert_called_with("MATCH (n {id: $id}) RETURN n", params)

    def test_query_failure(self):
        db = GraphDB()
        db.driver = MagicMock()
        mock_session = MagicMock()
        mock_session.run.side_effect = Exception("Query failed")
        db.driver.session.return_value.__enter__.return_value = mock_session

        with pytest.raises(Exception, match="Query failed"):
            db.query("INVALID QUERY")