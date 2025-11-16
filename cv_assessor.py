# Import Python modules
import os
from langgraph.graph import StateGraph, END
import getpass
import fitz
import time

# Import scripts
from scripts.logger import *
from scripts.nodes import *
from scripts.config import load_config

if __name__ == "__main__":

    ######## Set up config ########

    # Get config variables
    config = load_config()
    logfile_path = config["logfile"]
    cv_folder_path = config["cv_folder"]
    jd_path = config["jd_path"]
    outcome_path = config["outcome_path"]
    model = config["llm_model"]
    temperature = config["temperature"]
    top_p = config["top_p"]
    seed = config["seed"]

    ######## Set up log file ########

    # Initialise log file
    init_log(filepath=logfile_path)


    ######## Collect API key ########

    # Input groq api key
    groq_api_key = getpass.getpass("Groq api key: ")

    # Set environment variable
    os.environ["GROQ_API_KEY"] = groq_api_key


    # ######## Set up LLM ########

    llm = init_llm(model, temperature, top_p, seed, logfile_path)


    
    ######## LangGraph workflow ########

    try:
        # Import JD text
        with fitz.open(jd_path) as jd_file:
            jd_text = ""
            for page in jd_file:
                jd_text += page.get_text()
    except Exception as e:
        log_msg(msg=f"Error importing JD file: {e}",
                filepath=logfile_path)


    # Loop through each CV in the CV folder 
    for i, cv in enumerate(os.listdir(cv_folder_path)):

        log_msg(f'Assessing CV {i+1}/{len(os.listdir(cv_folder_path))}',
                filepath=logfile_path)
        
        # Get path of cv
        cv_path = os.path.join(cv_folder_path, cv)

        # Import CV text
        with fitz.open(cv_path) as cv_file:
            cv_text = ""
            for page in cv_file:
                cv_text += page.get_text()


        # Define graph
        workflow = StateGraph(State)

        # Add nodes to graph
        workflow.add_node("extract_skills_jd", extract_skills_jd)
        workflow.add_node("extract_info_cv", extract_info_cv)
        workflow.add_node("extract_skills_cv", extract_skills_cv)
        workflow.add_node("compare_matches", compare_matches)
        workflow.add_node("identify_gaps", identify_gaps)
        workflow.add_node("calculate_score", calculate_score)
        workflow.add_node("determine_next_step", determine_next_step)
        workflow.add_node("fast_track", fast_track)
        workflow.add_node("further_analysis", further_analysis)
        workflow.add_node("generate_explanation", generate_explanation)
        workflow.add_node("determine_outcome", determine_outcome)
        workflow.add_node("export_data", export_data)

        # Define edges
        workflow.set_entry_point("extract_skills_jd")
        workflow.add_edge("extract_skills_jd", "extract_info_cv")
        workflow.add_edge("extract_info_cv", "extract_skills_cv")
        workflow.add_edge("extract_skills_cv", "compare_matches")
        workflow.add_edge("compare_matches", "identify_gaps")
        workflow.add_edge("identify_gaps", "calculate_score")
        workflow.add_edge("calculate_score", "determine_next_step")
        workflow.add_conditional_edges(
            "determine_next_step",
            route_next_step,
            {
                "fast_track": "fast_track",
                "further_analysis": "further_analysis"
            }
        )
        workflow.add_edge("fast_track", "determine_outcome")
        workflow.add_edge("further_analysis", "generate_explanation")
        workflow.add_edge("generate_explanation", "determine_outcome")
        workflow.add_edge("determine_outcome", "export_data")
        workflow.add_edge("export_data", END)

        # Compile the graph
        app = workflow.compile()

        # Initiate state
        initial_state = {
                        "current_step": [], 
                        "next_step": [],
                        "llm_output": [],
                        "candidate_info": None,
                        "for_export": [],
                        "errors": [],
                        "jd_text": jd_text,
                        "cv_text": cv_text}
        
        # Run workflow / get final state
        final_state = app.invoke(initial_state)

        log_msg(f'Completed {i+1}/{len(os.listdir(cv_folder_path))} CVs',
                filepath=logfile_path)
        
        # Pause to reduce chances of reaching llm limits
        if i+1 < len(os.listdir(cv_folder_path)):
            time.sleep(10)

    

    ######## End script ########

    # Log script end
    log_msg(msg="Exiting script", filepath=logfile_path)
        

        






    


