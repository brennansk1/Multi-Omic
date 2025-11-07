from neo4j import GraphDatabase
import os
from typing import Dict, List, Any
import requests
from src.omiverse.logger import logger
import hashlib
import json

class GraphDB:
    def __init__(self, uri: str = None, user: str = None, password: str = None):
        """
        Initialize the GraphDB connection.

        Args:
            uri: Neo4j URI (e.g., bolt://localhost:7687)
            user: Neo4j username
            password: Neo4j password
        """
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        if not self.user or not self.password:
            raise ValueError("NEO4J_USER and NEO4J_PASSWORD environment variables must be set for secure connection.")
        self.driver = None
        self.cache = {}  # Simple in-memory cache for query results

    def connect(self):
        """Establish connection to Neo4j."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
                # Test connection
                with self.driver.session() as session:
                    session.run("RETURN 1")
                logger.info("Connected to Neo4j successfully.")
                return
            except Exception as e:
                logger.warning(f"Failed to connect to Neo4j (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    import time
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    logger.error(f"Failed to connect to Neo4j after {max_retries} attempts: {e}")
                    raise ValueError(f"Unable to connect to Neo4j database. Please check connection settings and ensure Neo4j is running.")

    def close(self):
        """Close the Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed.")

    def populate_backbone_schema(self, data: Dict[str, List[Dict[str, Any]]]):
        """
        Populate the backbone schema with public data.

        Args:
            data: Dictionary containing lists of data for each node type.
                   e.g., {'genes': [{'id': 'ENSG000001', 'name': 'Gene1'}], ...}
        """
        try:
            with self.driver.session() as session:
                # Create constraints for uniqueness
                session.run("CREATE CONSTRAINT gene_id IF NOT EXISTS FOR (g:Gene) REQUIRE g.id IS UNIQUE")
                session.run("CREATE CONSTRAINT protein_id IF NOT EXISTS FOR (p:Protein) REQUIRE p.id IS UNIQUE")
                session.run("CREATE CONSTRAINT metabolite_id IF NOT EXISTS FOR (m:Metabolite) REQUIRE m.id IS UNIQUE")
                session.run("CREATE CONSTRAINT pathway_id IF NOT EXISTS FOR (pw:Pathway) REQUIRE pw.id IS UNIQUE")
                session.run("CREATE CONSTRAINT goterm_id IF NOT EXISTS FOR (gt:GOTerm) REQUIRE gt.id IS UNIQUE")

                # Create nodes
                for gene in data.get('genes', []):
                    session.run("MERGE (g:Gene {id: $id, name: $name})", id=gene['id'], name=gene.get('name', ''))

                for protein in data.get('proteins', []):
                    session.run("MERGE (p:Protein {id: $id, name: $name})", id=protein['id'], name=protein.get('name', ''))

                for metabolite in data.get('metabolites', []):
                    session.run("MERGE (m:Metabolite {id: $id, name: $name})", id=metabolite['id'], name=metabolite.get('name', ''))

                for pathway in data.get('pathways', []):
                    session.run("MERGE (pw:Pathway {id: $id, name: $name})", id=pathway['id'], name=pathway.get('name', ''))

                for goterm in data.get('goterms', []):
                    session.run("MERGE (gt:GOTerm {id: $id, name: $name})", id=goterm['id'], name=goterm.get('name', ''))

                # Create relationships (example: Gene to GOTerm)
                for rel in data.get('gene_goterm_rels', []):
                    session.run("""
                        MATCH (g:Gene {id: $gene_id}), (gt:GOTerm {id: $goterm_id})
                        MERGE (g)-[:HAS_FUNCTION]->(gt)
                    """, gene_id=rel['gene_id'], goterm_id=rel['goterm_id'])

                logger.info("Backbone schema populated successfully.")
        except Exception as e:
            logger.error(f"Failed to populate backbone schema: {e}")
            raise ValueError(f"Error populating backbone schema: {str(e)}. Please check Neo4j database state and data format.")

    def populate_backbone(self, sources: List[str] = None):
        """
        Populate the backbone with public biological data from specified sources.

        Args:
            sources: List of sources to load (e.g., ['go', 'reactome']). If None, loads all available.
        """
        try:
            if sources is None:
                sources = ['go', 'reactome']

            data = {'genes': [], 'proteins': [], 'metabolites': [], 'pathways': [], 'goterms': [], 'gene_goterm_rels': []}

            if 'go' in sources:
                logger.info("Loading Gene Ontology data...")
                try:
                    # Fetch GO terms (simplified example - in practice, use GO API or pre-downloaded OBO file)
                    go_response = requests.get("https://www.ebi.ac.uk/QuickGO/services/annotation/search?geneProductId=ENSG00000139618&limit=10")
                    if go_response.status_code == 200:
                        go_data = go_response.json()
                        for item in go_data.get('results', []):
                            go_id = item.get('goId')
                            go_name = item.get('goName')
                            gene_id = item.get('geneProductId')
                            if go_id and go_name:
                                data['goterms'].append({'id': go_id, 'name': go_name})
                                if gene_id:
                                    data['gene_goterm_rels'].append({'gene_id': gene_id, 'goterm_id': go_id})
                    logger.info("Gene Ontology data loaded.")
                except Exception as e:
                    logger.warning(f"Failed to load Gene Ontology data: {e}")

            if 'reactome' in sources:
                logger.info("Loading Reactome pathways...")
                try:
                    # Fetch Reactome pathways (simplified example - in practice, use Reactome API)
                    reactome_response = requests.get("https://reactome.org/ContentService/data/pathways/top/48887")  # Example pathway
                    if reactome_response.status_code == 200:
                        pathways = reactome_response.json()
                        for pathway in pathways[:10]:  # Limit for demo
                            data['pathways'].append({'id': pathway.get('stId'), 'name': pathway.get('displayName')})
                    logger.info("Reactome pathways loaded.")
                except Exception as e:
                    logger.warning(f"Failed to load Reactome data: {e}")

            # Populate the schema with loaded data
            self.populate_backbone_schema(data)
            logger.info("Backbone population completed.")
        except Exception as e:
            logger.error(f"Failed to populate backbone: {e}")
            raise ValueError(f"Error populating backbone: {str(e)}. Please check network connectivity and external data sources.")

    def import_experimental_data(self, patient_id: str, sample_id: str, omics_type: str, data: Dict[str, float], batch_corrected: bool = False, provenance_id: str = None):
        """
        Import experimental data into the graph with FAIR provenance tracking.

        Args:
            patient_id: Patient ID
            sample_id: Sample ID
            omics_type: Type of omics data
            data: Dictionary of feature_id to value
            batch_corrected: Whether data has been batch corrected
            provenance_id: Provenance record ID for FAIR compliance
        """
        try:
            with self.driver.session() as session:
                # Create Patient and Sample nodes with provenance
                session.run("MERGE (p:Patient {id: $id})", id=patient_id)
                session.run("""
                    MERGE (s:Sample {id: $id, patient_id: $patient_id, omics_type: $omics_type, batch_corrected: $batch_corrected, provenance_id: $provenance_id})
                    MERGE (p:Patient {id: $patient_id})
                    MERGE (p)-[:HAS_SAMPLE]->(s)
                """, id=sample_id, patient_id=patient_id, omics_type=omics_type, batch_corrected=batch_corrected, provenance_id=provenance_id)

                # Create MEASURED_VALUE relationships with provenance
                for feature_id, value in data.items():
                    # Assume feature_id corresponds to Gene, Protein, etc.
                    node_label = self._get_node_label(omics_type)
                    session.run(f"""
                        MATCH (s:Sample {{id: $sample_id}}), (f:{node_label} {{id: $feature_id}})
                        MERGE (s)-[:MEASURED_VALUE {{value: $value, provenance_id: $provenance_id}}]->(f)
                    """, sample_id=sample_id, feature_id=feature_id, value=value, provenance_id=provenance_id)

                logger.info(f"Experimental data imported for patient {patient_id}, sample {sample_id} with FAIR provenance tracking.")
        except Exception as e:
            logger.error(f"Failed to import experimental data: {e}")
            raise ValueError(f"Error importing experimental data: {str(e)}. Please check data format and Neo4j database state.")

    def _get_node_label(self, omics_type: str) -> str:
        """Map omics type to node label."""
        mapping = {
            'rna_seq': 'Gene',
            'proteomics': 'Protein',
            'metabolomics': 'Metabolite'
        }
        return mapping.get(omics_type, 'Feature')

    def _get_cache_key(self, cypher_query: str, parameters: Dict[str, Any] = None) -> str:
        """Generate a cache key for the query."""
        query_str = cypher_query.strip()
        params_str = json.dumps(parameters or {}, sort_keys=True)
        combined = f"{query_str}|{params_str}"
        return hashlib.md5(combined.encode()).hexdigest()

    def query(self, cypher_query: str, parameters: Dict[str, Any] = None, use_cache: bool = True) -> List[Dict[str, Any]]:
        """
        Execute a Cypher query and return results, with optional caching.

        Args:
            cypher_query: The Cypher query string
            parameters: Query parameters
            use_cache: Whether to use cache for this query

        Returns:
            List of dictionaries representing query results
        """
        if use_cache:
            cache_key = self._get_cache_key(cypher_query, parameters)
            if cache_key in self.cache:
                logger.info("Returning cached query result")
                return self.cache[cache_key]

        try:
            with self.driver.session() as session:
                result = session.run(cypher_query, parameters or {})
                data = [record.data() for record in result]

            if use_cache:
                self.cache[cache_key] = data
                logger.info("Query result cached")

            return data
        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise ValueError(f"Database query failed: {str(e)}. Please check query syntax and database connectivity.")

    def clear_cache(self):
        """Clear the query cache."""
        self.cache.clear()
        logger.info("Query cache cleared")