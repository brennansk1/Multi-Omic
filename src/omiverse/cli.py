import typer
from rich.console import Console
import os
import shutil
from pathlib import Path
import logging
import asyncio
from src.omiverse.config import load_config
from src.omiverse.data_ingestion import ingest_data
from src.omiverse.analysis import orchestrate_analysis # New import
from src.omiverse.gnn_analysis import run_gnn_embed, run_gnn_predict
from src.omiverse.reporting import generate_report, serve_report
from src.omiverse.graph_db import GraphDB
from src.omiverse.logger import logger, set_log_level, reconfigure_logging
from src.omiverse.security import validate_project_name, validate_omics_type, validate_patient_id, sanitize_file_path, sanitize_user_input

app = typer.Typer()
gnn_app = typer.Typer()
console = Console()

@app.command()
def run(analysis_name: str = typer.Argument(..., help="Name of the analysis to run as defined in omiverse.yml.")):
    """
    Executes a multi-omics analysis based on the omiverse.yml configuration.

    This command loads the project configuration and orchestrates the specified analysis,
    integrating data from various omics sources for comprehensive biological insights.
    """
    sanitized_analysis_name = sanitize_user_input(analysis_name)
    logger.info(f"Running analysis: {sanitized_analysis_name}")

    async def async_run():
        try:
            config = load_config()
            logger.info("Configuration loaded successfully.")
            await orchestrate_analysis(sanitized_analysis_name, config)
            logger.info(f"Analysis {sanitized_analysis_name} completed successfully.")
        except Exception as e:
            logger.error(f"Error during analysis execution: {e}")
            raise typer.Exit(code=1)

    asyncio.run(async_run())

@app.callback()
def main(
    log_level: str = typer.Option("INFO", "--log-level", help="Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)."),
    log_file: str = typer.Option(None, "--log-file", help="Path to log file for output (enables file logging with rotation)."),
    structured: bool = typer.Option(False, "--structured", help="Enable structured JSON logging format.")
):
    """
    Omiverse CLI for multi-omic data analysis and integration.
    """
    # Reconfigure logging with new options
    reconfigure_logging(log_level=log_level, log_file=log_file, structured=structured)
    logger.info("Welcome to Omiverse CLI!")

@app.command()
def init(project_name: str = typer.Argument(..., help="Name of the new Omiverse project."), populate_backbone: bool = typer.Option(True, "--populate-backbone/--no-populate-backbone", help="Whether to populate the graph with public biological data.")):
    """
    Initializes a new Omiverse project with the necessary directory structure and files.

    Creates a complete project scaffold including data, results, and notebooks directories,
    along with a default omiverse.yml configuration file and Docker setup. Optionally
    populates the graph database with public biological backbone data for immediate use.
    """
    validated_project_name = validate_project_name(project_name)
    project_path = Path(validated_project_name)

    if project_path.exists():
        logger.error(f"Directory '{project_name}' already exists. Aborting.")
        raise typer.Exit(code=1)

    try:
        # Create project directory
        project_path.mkdir(parents=True, exist_ok=False)
        logger.info(f"Created project directory: {project_path}")

        # Create subdirectories
        (project_path / "data").mkdir()
        (project_path / "results").mkdir()
        (project_path / "notebooks").mkdir()
        logger.info("Created subdirectories: data, results, notebooks")

        # Create omiverse.yml
        omiverse_yml_content = f"""version: 1.0
project_name: '{validated_project_name}'

data_sources: []

metadata:
  path: ''
  patient_id_col: ''
  batch_variables: []
  target_variable: ''

analysis: []
"""
        (project_path / "omiverse.yml").write_text(omiverse_yml_content)
        logger.info(f"Created {project_path / 'omiverse.yml'}")

        # Copy docker-compose.yml
        current_dir = Path(__file__).parent.parent.parent # This gets to the project root
        docker_compose_src = current_dir / "docker-compose.yml"
        docker_compose_dest = project_path / "docker-compose.yml"
        shutil.copy(docker_compose_src, docker_compose_dest)
        logger.info(f"Copied {docker_compose_src} to {docker_compose_dest}")

        if populate_backbone:
            logger.info("Populating graph backbone with public biological data...")
            try:
                graph_db = GraphDB()
                graph_db.connect()
                graph_db.populate_backbone()
                graph_db.close()
                logger.info("Graph backbone populated successfully.")
            except Exception as e:
                logger.warning(f"Failed to populate backbone: {e}. Project created without backbone data.")

        logger.info(f"Omiverse project '{validated_project_name}' successfully scaffolded!")
        logger.info(f"Navigate into your new project: cd {validated_project_name}")

    except Exception as e:
        logger.error(f"Error during project scaffolding: {e}")
        # Clean up partially created directory if an error occurs
        if project_path.exists():
            shutil.rmtree(project_path)
            logger.warning(f"Cleaned up partially created directory: {project_path}")
        raise typer.Exit(code=1)

@app.command()
def import_data(
    file: Path = typer.Argument(..., help="Path to the input data file (supports CSV, TSV, AnnData .h5ad, MuData .h5mu, VCF, Excel .xlsx/.xls)."),
    omics_type: str = typer.Option(..., "--type", "-t", help="Type of omics data (e.g., rna_seq, metabolomics)."),
    patient_id: str = typer.Option(..., "--patient_id", "-p", help="Patient ID associated with the data."),
):
    """
    Imports and harmonizes multi-omic data into the Omiverse project.

    Supports various formats including CSV, TSV, AnnData (.h5ad), MuData (.h5mu), VCF, and Excel (.xlsx/.xls).
    Automatically harmonizes data, applies batch correction if configured, and integrates into the graph database.
    """
    # Sanitize and validate inputs
    sanitized_file = sanitize_file_path(file)
    validated_omics_type = validate_omics_type(omics_type)
    validated_patient_id = validate_patient_id(patient_id)

    logger.info(f"Calling import command with file: {sanitized_file}, omics_type: {validated_omics_type}, patient_id: {validated_patient_id}")

    if not sanitized_file.exists():
        logger.error(f"File does not exist: {sanitized_file}")
        raise typer.Exit(code=1)

    supported_extensions = ['.csv', '.tsv', '.h5ad', '.h5mu', '.vcf', '.xlsx', '.xls']
    if sanitized_file.suffix.lower() not in supported_extensions:
        logger.error(f"Unsupported file format: {sanitized_file.suffix}. Supported formats: {', '.join(supported_extensions)}")
        raise typer.Exit(code=1)

    try:
        config = load_config()
        logger.info("Configuration loaded successfully.")
        ingest_data(file_path=sanitized_file, omics_type=validated_omics_type, patient_id=validated_patient_id, config=config)
        if 'batch_variables' in config.get('metadata', {}):
            logger.info("Batch correction applied during data ingestion.")
        logger.info("Data ingestion and graph import completed.")
    except Exception as e:
        logger.error(f"Error during data import: {e}")
        raise typer.Exit(code=1)

@app.command()
def hello():
    """
    Says hello from Omiverse.

    A simple greeting command to verify CLI installation and basic functionality.
    """
    logger.info("Hello from Omiverse!")

@app.command()
def explore(serve: bool = typer.Option(False, "--serve", help="Start a web server to serve the generated report locally.")):
    """
    Generates and optionally serves interactive project reports.

    Creates comprehensive HTML reports with visualizations of analysis results,
    data summaries, and interactive dashboards. Use --serve to launch a local
    web server for viewing the reports in a browser.
    """
    logger.info("explore command called")

    try:
        config = load_config()
        logger.info("Configuration loaded successfully.")
        generate_report(config)
        logger.info("Report generated successfully.")

        if serve:
            serve_report()
    except Exception as e:
        logger.error(f"Error during report generation: {e}")
        raise typer.Exit(code=1)

@app.command()
def status():
    """
    Check the status of the Omiverse project, including Neo4j connection and configuration health.
    """
    logger.info("Checking project status...")

    try:
        # Check Neo4j connection
        graph_db = GraphDB()
        graph_db.connect()
        console.print("[green]✓ Neo4j connection: Healthy[/green]")
        graph_db.close()
    except Exception as e:
        console.print(f"[red]✗ Neo4j connection: Failed - {e}[/red]")
        raise typer.Exit(code=1)

    try:
        # Check configuration
        config = load_config()
        console.print("[green]✓ Configuration: Loaded successfully[/green]")
    except Exception as e:
        console.print(f"[red]✗ Configuration: Failed to load - {e}[/red]")
        raise typer.Exit(code=1)

    console.print("[green]Project status: All checks passed[/green]")

@app.command()
def clean(confirm: bool = typer.Option(False, "--confirm", help="Confirm deletion of experimental data to proceed.")):
    """
    Safely clean experimental project data from the graph database.

    This command removes all experimental data (samples and measurements) while preserving
    backbone data. Use --confirm to proceed with the operation.
    """
    if not confirm:
        console.print("[yellow]Warning: This will delete all experimental data from the graph database.[/yellow]")
        console.print("[yellow]Use --confirm to proceed with cleaning.[/yellow]")
        return

    logger.info("Cleaning experimental project data...")

    try:
        graph_db = GraphDB()
        graph_db.connect()

        with graph_db.driver.session() as session:
            # Delete experimental data: Samples and their relationships
            session.run("MATCH (s:Sample) DETACH DELETE s")
            # Optionally delete Patient nodes if they have no samples, but keep for now

        console.print("[green]✓ Experimental data cleaned successfully[/green]")
        graph_db.close()
    except Exception as e:
        console.print(f"[red]✗ Error during cleaning: {e}[/red]")
        raise typer.Exit(code=1)

@gnn_app.command()
def embed(
    inputs: list[str] = typer.Option([], "--inputs", "-i", help="Comma-separated list of omics inputs (e.g., rna_seq, metabolomics)."),
    model: str = typer.Option("GAT", "--model", "-m", help="GNN model to use (e.g., GCN, GAT, GTN)."),
):
    """
    Performs GNN embedding on multi-omic data.

    Generates low-dimensional embeddings from multi-omic graphs using specified
    Graph Neural Network models. Useful for dimensionality reduction and
    visualization of complex biological relationships.
    """
    sanitized_inputs = [validate_omics_type(inp) for inp in inputs]
    sanitized_model = sanitize_user_input(model)
    logger.info(f"Running GNN embed with inputs: {sanitized_inputs}, model: {sanitized_model}")

    async def async_embed():
        try:
            config = load_config()
            logger.info("Configuration loaded successfully.")
            await run_gnn_embed(inputs=sanitized_inputs, model=sanitized_model, config=config)
            logger.info("GNN embedding completed.")
        except Exception as e:
            logger.error(f"Error during GNN embedding: {e}")
            raise typer.Exit(code=1)

    asyncio.run(async_embed())

@gnn_app.command()
def predict(
    inputs: list[str] = typer.Option([], "--inputs", "-i", help="Comma-separated list of omics inputs (e.g., rna_seq, metabolomics)."),
    model: str = typer.Option("GAT", "--model", "-m", help="GNN model to use (e.g., GCN, GAT, GTN)."),
    target_variable: str = typer.Option(..., "--target", "-t", help="Target variable for supervised prediction."),
):
    """
    Performs GNN prediction on multi-omic data.

    Uses Graph Neural Networks for supervised learning tasks such as disease
    prediction, drug response modeling, or biomarker identification from
    multi-omic data integrated in graph structures.
    """
    sanitized_inputs = [validate_omics_type(inp) for inp in inputs]
    sanitized_model = sanitize_user_input(model)
    sanitized_target = sanitize_user_input(target_variable)
    logger.info(f"Running GNN predict with inputs: {sanitized_inputs}, model: {sanitized_model}, target_variable: {sanitized_target}")

    async def async_predict():
        try:
            config = load_config()
            logger.info("Configuration loaded successfully.")
            await run_gnn_predict(inputs=sanitized_inputs, model=sanitized_model, target_variable=sanitized_target, config=config)
            logger.info("GNN prediction completed.")
        except Exception as e:
            logger.error(f"Error during GNN prediction: {e}")
            raise typer.Exit(code=1)

    asyncio.run(async_predict())

app.add_typer(gnn_app, name="gnn", help="Graph Neural Network operations for multi-omic analysis.")

if __name__ == "__main__":
    app()