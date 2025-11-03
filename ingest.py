from pipelines.ingest import IngestionPipeline

from glob import glob

ingest_pipeline = IngestionPipeline()

async def run(file_path: str):
    response = await ingest_pipeline.run(file_path)
    return response

async def batch_run(folder_path: str):
    failed_files = []
    files = glob(folder_path.rstrip("/") + "/*.pdf")
    for file in files:
        try:
            await run(file)
        except:
            failed_files.append(file)

    return failed_files