# Import Python modules
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from typing_extensions import Annotated
from typing import TypedDict, List
import operator
import re
import csv

# Import scripts
from scripts.logger import *
from scripts.config import load_config


######## Set up ########

# Get config variables
config = load_config()
model = config["llm_model"]
temperature = config["temperature"]
top_p = config["top_p"]
seed = config["seed"]
logfile_path = config["logfile"]

# Set up llm
llm = None

def init_llm(model, temperature, top_p, seed, logfile_path):
    # Make llm variable global
    global llm
    
    try:
        # Set up Groq LLM
        llm = ChatGroq(
                model_name=model,
                temperature=temperature,
                model_kwargs={"top_p": top_p, "seed": seed}
            )
        log_msg(msg="Groq llm setup completed", filepath=logfile_path)
    except Exception as e:
        log_msg(msg=f"Error setting up Groq LLM: {e}"
                ,filepath=logfile_path)
    return llm

# Define state structure
class State(TypedDict):
    current_step: Annotated[List, operator.add]
    next_step: Annotated[List, operator.add]
    llm_output: Annotated[List, operator.add]
    candidate_info: dict
    for_export: Annotated[List, operator.add]
    errors: Annotated[List, operator.add]
    jd_text: str 
    cv_text: str


######## Nodes ########

def extract_skills_jd(state: State) -> State:
    ''' 
    Extract skills required from job description
    '''

    try:
        # Create prompt template
        prompt = ChatPromptTemplate.from_template(
            """ 
            Please retrieve the following from the job description.
            1. List of tools and software the candidate should know (e.g. Python, Microsft Azure)
            2. List of skills the candidate should know (e.g. Generative AI, machine learning)
            3. Any education requirements (e.g. MBA)
            4. Summary of key experiences candidate should have, in dot points

            Job description:
            {jd}
            """
        )

        # Get llm response
        response = llm.invoke(prompt.format_messages(jd=state["jd_text"]))

        # Log msg
        msg = f"extract_skills_jd completed"
        log_msg(msg=msg, filepath=logfile_path)
        log_msg(msg=f"llm output:\n{response.content}", 
                print_msg=False,
                filepath=logfile_path)


        return { "llm_output": [response.content], 
                "current_step": ["extract_skills_jd"],
                "next_step": ["extract_info_cv"] }
    
    except Exception as e:
        error_msg = f'extract_skills_jd error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "current_step": ["extract_skills_jd"],
                "next_step": ["extract_info_cv"] }



def extract_info_cv(state: State) -> State:
    ''' 
    Extract candidate details from CV.
    Only use on dummy data (for privacy protection)
    '''

    try: 
        # Create prompt templates
        prompt_name = ChatPromptTemplate.from_template(
            """ 
            Please extract the candidate name. Return only the name.

            Candidate CV:
            {cv}
            """
        )
        prompt_email = ChatPromptTemplate.from_template(
            """ 
            Please extract the candidate email. 
            Return only the email if present.
            If no email is available, return N/A.

            Candidate CV:
            {cv}
            """
        )
        prompt_email = ChatPromptTemplate.from_template(
            """ 
            Please extract the candidate email. 
            Return only the email if present.
            If no email is available, return N/A.

            Candidate CV:
            {cv}
            """
        )
        prompt_phone = ChatPromptTemplate.from_template(
            """ 
            Please extract the candidate phone number. 
            Return only the phone number if present.
            If no phone number is available, return N/A.

            Candidate CV:
            {cv}
            """
        )

        # Get llm responses
        response_name = llm.invoke(prompt_name.format_messages(cv=state["cv_text"]))
        response_email = llm.invoke(prompt_email.format_messages(cv=state["cv_text"]))
        response_phone = llm.invoke(prompt_phone.format_messages(cv=state["cv_text"]))

        # Add candidate info to state
        state["candidate_info"] = {
            "name": response_name.content,
            "email": response_email.content,
            "phone": response_phone.content
        }

        # Log msg
        msg = f"""extract_info_cv completed"""
        log_msg(msg=msg, filepath=logfile_path)
        llm_output_msg = f"Name: {state['candidate_info']['name']} \nEmail: {state['candidate_info']['email']} \nPhone: {state['candidate_info']['phone']}"
        log_msg(msg=f'llm output:\n{llm_output_msg}', 
                print_msg=False,
                filepath=logfile_path)

        return { "llm_output": [llm_output_msg], 
                "for_export": [response_name.content, response_email.content, response_phone.content],
                "current_step": ["extract_info_cv"],
                "next_step": ["extract_skills_cv"] }
    
    except Exception as e:
        error_msg = f'extract_info_cv error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "for_export": ["", "", ""],
                "current_step": ["extract_info_cv"],
                "next_step": ["extract_skills_cv"] }
    


def extract_skills_cv(state: State) -> State:
    ''' 
    Extract candidate skills from CV
    '''

    try:
        # Create prompt template
        prompt = ChatPromptTemplate.from_template(
            """ 
            Please retrieve the following from the CV.
            1. List of tools and software the candidate knows (e.g. Python, Microsft Azure)
            2. List of skills (e.g. Generative AI, machine learning)
            3. Candidate's education (e.g. Bachelor of Computer Science)
            4. Brief summary of candidate's experience, in dot points

            Candidate CV:
            {cv}
            """
        )

        # Get llm response
        response = llm.invoke(prompt.format_messages(cv=state["cv_text"]))

        # Log msg
        msg = f"""extract_skills_cv completed"""
        log_msg(msg=msg, filepath=logfile_path)
        log_msg(msg=f'llm output:\n{response.content}', 
                print_msg=False,
                filepath=logfile_path)

        return { "llm_output": [response.content], 
                "current_step": ["extract_skills_cv"],
                "next_step": ["compare_matches"] }
    
    except Exception as e:
        error_msg = f'extract_skills_cv error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "current_step": ["extract_skills_cv"],
                "next_step": ["compare_matches"] }




def compare_matches(state: State) -> State:
    """
    Compare summarized JD and CV skills to find matches.
    """

    try:
        # Retrieve summaries from previous nodes
        idx_jd = state["current_step"].index("extract_skills_jd")
        jd_summary = state["llm_output"][idx_jd]
        idx_cv = state["current_step"].index("extract_skills_cv")
        cv_summary = state["llm_output"][idx_cv]

        # Create prompt template 
        prompt = ChatPromptTemplate.from_template(
            """
            Compare the following job description and CV summaries.
            List the skills/experience the candidate possesses from the JD.
            Do not list what the candidate is lacking.
            Provide the response in dot points only.

            Job Description Summary:
            {jd_summary}

            CV Summary:
            {cv_summary}
            """
        )
        
        # Get llm response
        response = llm.invoke(prompt.format_messages(jd_summary=jd_summary, cv_summary=cv_summary))


        # Log msg
        msg = f"""compare_matches completed"""
        log_msg(msg=msg, filepath=logfile_path)
        log_msg(msg=f'llm output:\n{response.content}', 
                print_msg=False,
                filepath=logfile_path)

        return { "llm_output": [response.content], 
                "for_export": [response.content],
                "current_step": ["compare_matches"],
                "next_step": ["identify_gaps"] }
    
    except Exception as e:
        error_msg = f'compare_matches error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "for_export": [''],
                "current_step": ["compare_matches"],
                "next_step": ["identify_gaps"] }



def identify_gaps(state: State) -> State:
    """
    Identify missing skills/experience in the candidate's CV 
    """

    try:
        # Retrieve summaries from previous nodes
        idx_jd = state["current_step"].index("extract_skills_jd")
        jd_summary = state["llm_output"][idx_jd]
        idx_cv = state["current_step"].index("extract_skills_cv")
        cv_summary = state["llm_output"][idx_cv]

        prompt = ChatPromptTemplate.from_template(
            """
            Using the job description and CV summaries, list the skills/experience
            that the candidate is missing.
            Provide the response in dot points only.

            Job Description Summary:
            {jd_summary}

            CV Summary:
            {cv_summary}
            """
        )

        response = llm.invoke(prompt.format_messages(jd_summary=jd_summary, cv_summary=cv_summary))


        # Log msg
        msg = f"""identify_gaps completed"""
        log_msg(msg=msg, filepath=logfile_path)
        log_msg(msg=f'llm output:\n{response.content}', 
                print_msg=False,
                filepath=logfile_path)

        return { "llm_output": [response.content], 
                "for_export": [response.content],
                "current_step": ["identify_gaps"],
                "next_step": ["calculate_score"] }
    
    except Exception as e:
        error_msg = f'identify_gaps error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "for_export": [''],
                "current_step": ["identify_gaps"],
                "next_step": ["calculate_score"] }



def calculate_score(state: State) -> State:
    """
    Rate candidate suitability based on matched and missing skills (summaries).
    """

    try:
        # Get matching skills and skill gaps from state
        idx_match = state["current_step"].index("compare_matches")
        matches = state["llm_output"][idx_match]
        idx_gap = state["current_step"].index("identify_gaps")
        gaps = state["llm_output"][idx_gap]

        # Create prompt template
        prompt = ChatPromptTemplate.from_template(
            """
            Based on the candidate's matched skills/experience and missing skills, 
            give a suitability score out of 5 where:
            1 = very little matched skills compared to missing
            3 = similar amount of missing and matched skills
            5 = very little missing skills compared to matched
            Do not provide reasoning, only provide the score in the format "Score = n".

            Matches:
            {matches}

            Gaps:
            {gaps}
            """
        )

        # Get llmm response
        response = llm.invoke(prompt.format_messages(matches=matches, gaps=gaps))


        # Log msg
        msg = f"""calculate_score completed"""
        log_msg(msg=msg, filepath=logfile_path)
        log_msg(msg=f'llm output:\n{response.content}', 
                print_msg=False,
                filepath=logfile_path)

        return { "llm_output": [response.content], 
                "current_step": ["calculate_score"],
                "next_step": ["determine_next_step"] }
    
    except Exception as e:
        error_msg = f'calculate_score error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "current_step": ["calculate_score"],
                "next_step": ["determine_next_step"] }



def determine_next_step(state: State) -> State:
    """
    Decide whether the candidate should be fast-tracked or require further analysis.
    """

    try:
        idx_score = state["current_step"].index("calculate_score")
        score_text = state["llm_output"][idx_score]
        print(f"score text: {score_text}")
        

        # get numeric score from LLM text
        match = re.search(r'\b([1-5])\b', score_text)
        score = int(match.group(1)) if match else 0

        # Decide path
        if score >= 4:
            next_step = "fast_track"
            fast_track = "Y"
            further_analysis = "N"
        else:
            next_step = "further_analysis"
            fast_track = "N"
            further_analysis = "Y"


        # Log msg
        msg = f"""determine_next_step completed"""
        log_msg(msg=msg, filepath=logfile_path)
        llm_output_msg = f"Next step: {next_step} (score={score})"
        log_msg(msg=f'llm output:\n{llm_output_msg}', 
                print_msg=False,
                filepath=logfile_path)

        # Print just the score
        print(f'Score: {score}\n')

        return { "llm_output": [llm_output_msg], 
                    "for_export": [score, fast_track, further_analysis],
                    "current_step": ["determine_next_step"],
                    "next_step": [next_step] }
    
    except Exception as e:
        error_msg = f'calculate_score error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "for_export": ['', '', ''],
                "current_step": ["determine_next_step"],
                "next_step": ["further_analysis"] }



def route_next_step(state):
    """  
    Get next step for workflow nodes
    """
    # list of all steps chosen (only one of fast track or further analysis should be in it)
    step = state["next_step"]
    if "fast_track" in step:
        return "fast_track"
    elif "further_analysis" in step:
        return "further_analysis"
    else:
        return None  



def fast_track(state: State) -> State:
    """
    Candidate is highly suitable — fast-track for interview.
    """

    # Log msg
    msg = f"""fast_track completed"""
    log_msg(msg=msg, filepath=logfile_path)
    llm_output_msg = "Candidate is fast-tracked for interview."
    log_msg(msg=f'output:\n{llm_output_msg}', 
            print_msg=False,
            filepath=logfile_path)

    return { "llm_output": [llm_output_msg], 
                "current_step": ["fast_track"],
                "next_step": ["determine_outcome"] }



def further_analysis(state: State) -> State:
    """
    Candidate requires deeper review or manual analysis.
    """

    # Log msg
    msg = f"""further_analysis completed"""
    log_msg(msg=msg, filepath=logfile_path)
    llm_output_msg = "Candidate requires further analysis before decision."
    log_msg(msg=f'output:\n{llm_output_msg}', 
            print_msg=False,
            filepath=logfile_path)
    
    return { "llm_output": [llm_output_msg], 
                "current_step": ["further_analysis"],
                "next_step": ["generate_explanation"] }



def generate_explanation(state: State) -> State:
    """
    Generate explanation only if candidate required further analysis.
    """

    try: 
        if "fast_track" in state["current_step"]:
            # Skip explanation for fast-tracked candidates
            state["current_step"].append("determine_outcome")
            return state
        else:

            # Otherwise, generate explanation 
            idx_match = state["current_step"].index("compare_matches")
            matches = state["llm_output"][idx_match]
            idx_gap = state["current_step"].index("identify_gaps")
            gaps = state["llm_output"][idx_gap]
            idx_score = state["current_step"].index("calculate_score")
            score = state["llm_output"][idx_score]
            idx_analysis = state["current_step"].index("further_analysis")
            further_analysis_output = state["llm_output"][idx_analysis]

            prompt = ChatPromptTemplate.from_template(
                """
                Provide an explanation of the candidate assessment. 
                Use dot points.

                Matched Skills:
                {matches}

                Missing Skills:
                {gaps}

                Score:
                {score}

                Branch Outcome:
                {branch_message}
                """
            )

            response = llm.invoke(prompt.format_messages(
                matches=matches, 
                gaps=gaps, 
                score=score,
                branch_message=further_analysis_output
            ))

            # Log msg
            msg = f"""generate_explanation completed"""
            log_msg(msg=msg, filepath=logfile_path)
            log_msg(msg=f'llm output:\n{response.content}', 
                    print_msg=False,
                    filepath=logfile_path)

            return { "llm_output": [response.content], 
                        "current_step": ["generate_explanation"],
                        "next_step": ["determine_outcome"] }
    except Exception as e:
        error_msg = f'generate_explanation error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "current_step": ["generate_explanation"],
                "next_step": ["determine_outcome"] }
    


def determine_outcome(state: State) -> State:
    """
    Decide whether to give the candidate an interview.
    Uses fast_track output if candidate was fast-tracked,
    otherwise evaluates the explanation from generate_explanation.
    """

    try: 
        # Check if candidate was fast-tracked
        if "fast_track" in state["current_step"]:
            idx = state["current_step"].index("fast_track")
            fast_track_msg = state["llm_output"][idx]
        else:
            fast_track_msg = False
            

        if fast_track_msg:
            # Candidate is automatically approved if score was >=4
            outcome = "Interview"
            reasoning = "Candidate CV scored 4+/5 and is therefore fast-tracked for interview"
        else:
            # Candidate went through further_analysis if score was <4

            # Retrieve explanation
            idx = state["current_step"].index("generate_explanation")
            explanation = state["llm_output"][idx]
            
            # Create prompt template
            prompt = ChatPromptTemplate.from_template(
                """
                Based on the following explanation of the candidate assessment, 
                decide whether the candidate should be given an interview.
                If the candidate has significantly more missing skills than matched skills, then we should not interview them.

                Note: Respond with either "Interview" or "No Interview", do not provide an explanation.

                Explanation:
                {explanation}
                """
            )

            # Get llm output
            response = llm.invoke(prompt.format_messages(explanation=explanation))
            outcome = response.content

            # Reasoning is output of generate_explanation that was used to determine interview vs. no interview
            reasoning = explanation  

        # Log msg
        msg = f"""determine_outcome completed"""
        log_msg(msg=msg, filepath=logfile_path)
        llm_output_msg = f"Outcome: {outcome}\nReasoning:\n{reasoning}"
        log_msg(msg=f'llm output:\n{llm_output_msg}', 
                print_msg=False,
                filepath=logfile_path)
    
        # print just the outcome (Interview or no interview)
        print(f"Outcome: {outcome}\n")

        
        return { "llm_output": [llm_output_msg], 
                    "for_export": [reasoning, outcome],
                        "current_step": ["determine_outcome"],
                        "next_step": ["export_data"] }
    except Exception as e:
        error_msg = f'determine_outcome error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)

        return { "llm_output": [''], 
                "errors": [error_msg],
                "for_export": ['', ''],
                "current_step": ["determine_outcome"],
                "next_step": ["export_data"] }
    


def export_data(state: State) -> State:
    """ 
    Export data to CSV
    """

    try:
        # Define headers for outcome CSV
        headers = ["name", 
                "email", 
                "phone", 
                "relevant_skills", 
                "gaps", 
                "cv_score", 
                "fast_track", 
                "further_analysis", 
                "outcome_reason", 
                "outcome",
                "errors"]
        
        # Get row to export, including any errors
        export_row = state["for_export"] + ['; '.join(state['errors'])]
        
        # Assign file paths
        outcome_path = 'output/outcome.csv'

        # To check if file exists
        outcome_file = os.path.isfile('output/outcome.csv')

        with open(outcome_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # Write headers only if the file is new
            if not outcome_file:
                writer.writerow(headers)

            # Write the data row
            writer.writerow(export_row)

        # Log msg
        msg = f"""export_data completed"""
        log_msg(msg=msg, filepath=logfile_path)
        log_msg(msg=f"Outcome exported to {outcome_path}",
                filepath=logfile_path)

        return { "current_step": ["export_data"],
                "next_step": ["end"] }
    except Exception as e:
        error_msg = f'determine_outcome error: {e}'

        # Log error msg
        log_msg(msg=error_msg, filepath=logfile_path)
        
        return {"errors": [error_msg],
                "current_step": ["export_data"],
                "next_step": ["end"] }