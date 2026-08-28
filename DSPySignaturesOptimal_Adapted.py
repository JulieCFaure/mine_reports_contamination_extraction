import dspy
from typing import Optional
from pydantic import BaseModel, Field

# identified optimal signatures, adapted for final concern type catergories list

# for model="openai/meta-llama/Llama-3.2-3B-Instruct"  and model="ollama/mistral" (local)
# both worked poorly. this is the simplest signature I could find that still has the structure we want. Anything more complex just makes the performance worse.

class ContaminantMentions_ollama(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF.")

    mentions_json: str = dspy.OutputField(
        desc=(
        "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
        "A 'concern' mention must include at least one of: "
        "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
        "(b) explicit 'contaminant of concern' or similar wording, "
        "(c) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
        "(d) explicit mention of the contaminant as a parameter of interest. "
        "(e) explicit mention of the contaminant as a concern related to data quality limitations. "
        "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
        "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
        "Schema (exact keys, no extra keys):\n"
        "[{\n"
        "  \"contaminant\": \"<string>\",\n"
        "  \"concern_type\": \"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|parameter of interest|data-quality limitation>\",\n"
        "  \"evidence\": \"<verbatim snippet <= 25 words>\",\n"
        "  \"context\": \"<paraphrase <= 30 words>\"\n"
        "}]\n\n"
        )
    )
    
class ContaminantMentions_ollama2(dspy.Signature): # simple rules added
    text: str = dspy.InputField(desc="Chunk text from ONE PDF.")

    mentions_json: str = dspy.OutputField(
        desc=(
        "Return ONLY valid JSON array of contaminant mentions that are discussed as a CONCERN. "
        "A 'concern' mention must include at least one of: "
        "(a) exceedance/above guideline/standard/limit/non-compliance wording, "
        "(b) explicit 'contaminant of concern' or similar wording, "
        "(c) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant, "
        "(d) explicit mention of the contaminant as a parameter of interest. "
        "(e) explicit mention of the contaminant as a concern related to data quality limitations. "
        "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern "
        "(e.g., 'exceeds guideline', 'elevated relative to baseline', 'risk to aquatic life'). "
        "Schema (exact keys, no extra keys):\n"
        "[{\n"
        "  \"contaminant\": \"<string>\",\n"
        "  \"concern_type\": \"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|parameter of interest|data-quality limitation>\",\n"
        "  \"evidence\": \"<verbatim snippet <= 25 words>\",\n"
        "  \"context\": \"<paraphrase <= 30 words>\"\n"
        "}]\n"
        "Rules:\n"
        "- Evidence must be verbatim.\n"
        "- Evidence must include the contaminant phrase.\n"
        "- If none, return [].\n\n"
        )
    )

class ContaminantMentions_ollama3(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY valid JSON (no markdown, no commentary) as a JSON array.\n"
            "Return at most 10 items. One item per unique contaminant (deduplicate by contaminant name).\n"
            "Include ONLY mentions discussed as a CONCERN. A concern must include at least one of:\n"
            "(a) exceedance/above guideline/standard/limit/non-compliance wording,\n"
            "(b) explicit 'contaminant of concern' or similar wording,\n"
            "(c) qualitative concern language like 'elevated', 'problematic', 'worsening' tied to the contaminant,\n"
            "(d) explicit mention of the contaminant as a parameter of interest. "
            "(e) explicit mention of the contaminant as a concern related to data quality limitations. "
            "IGNORE purely descriptive monitoring/measurement listings, tables, and graphs unless they explicitly state concern.\n\n"
            "Schema (exact keys, no extra keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<exceedance of guideline or regulatory limit|elevated levels|increasing trend|decreasing trend|parameter of interest|data-quality limitation>\",\n"
            "  \"evidence\": \"<verbatim snippet <= 25 words>\",\n"
            "  \"context\": \"<paraphrase <= 30 words>\",\n"
            "  \"confidence\": <float between 0 and 1>\n"
            "}]\n\n"
            "Hard rules:\n"   # added on 1/21/2026 to reuce the number of tokens used (reduces the length of stuff the LM would want to return)
            "- evidence MUST be a verbatim snippet from the input text and <= 25 words.\n"
            "- context MUST be <= 30 words.\n"
            "- If there are more than 10 candidates, keep the 10 strongest/most explicit concerns.\n"
            "- If none, return []."
        )
    )

# then with Qwen, could get better results with more complexity
# for Qwen 

class ContaminantMentions_Qwen(dspy.Signature):
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    mentions_json: str = dspy.OutputField(desc=(
        "Return ONLY valid JSON array (no markdown, no commentary). Use double quotes only.\n\n"
        "Goal: Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

        "A contaminant mention is a CONCERN if the text indicates at least one of:\n"
        "(a) Exceedance / non-compliance: exceeds/greater than/above guideline/standard/limit/permit; non-compliance.\n"
        "(b) Elevated/near-threshold: elevated, high, problematic; near guideline; >80% of guideline; above baseline/reference range.\n"
        "(c) Temporal trend: increasing or decreasing over time (NOT spatial patterns; NOT model-vs-observed comparisons).\n"
        "(d) Data-quality limitation involving the contaminant (e.g., detection limit/reporting limit too high, DL not meeting permit requirements). \n"
        "(e) Mention of the contaminant as a parameter of interest.\n\n"

        "CRITICAL: Avoid generic group terms.\n"
        "- Do NOT output \"metal\"/\"metals\" if specific contaminants are named.\n"
        "- If the text lists specific contaminants, output one object PER named contaminant.\n\n"
        "CRITICAL: Do NOT output chemical symbols (Fe, Cu, As, U, etc.). Spell out names.\n\n"

        "Allowed concern_type values (MUST choose one of these EXACT strings):\n"
        "- \"exceedance of guideline or regulatory limit\"\n"
        "- \"elevated levels\"\n"
        "- \"increasing trend\"\n"
        "- \"decreasing trend\"\n"
        "- \"parameter of interest\"\n"
        "- \"data-quality limitation\"\n\n"

        "Mapping rules:\n"
        "- \"greater than a limit\" / \">\" / \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
        "- \"above a range\" (baseline/reference range) without specifying the limit => \"elevated levels\".\n\n"

        "Schema (exact keys):\n"
        "[{\n"
        "  \"contaminant\": \"<string>\",\n"
        "  \"concern_type\": \"<one allowed value above>\",\n"
        "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
        "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
        "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline/permit is named, put it here; else empty string>\",\n"
        "  \"confidence\": <number between 0 and 1>\n"
        "}]\n\n"

        "Rules:\n"
        "- Evidence must be verbatim and must include the contaminant phrase.\n"
        "- Do NOT invent limits, locations, or values.\n"
        "- If none, return []."
    ))

# now with gpt-oss-120b:together

# good option 1
class ContaminantMentions_gpt_oss_1(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

            "A contaminant mention is a CONCERN if the text explicitly indicates at least one of the following:\n"
            "(a) Exceedance / non-compliance: exceeds, greater than, above guideline, standard, limit, or permit; non-compliance.\n"
            "(b) Elevated / near-threshold: elevated, high, problematic, near guideline, >80% of guideline, or above baseline/reference range.\n"
            "(c) Temporal trend: increasing or decreasing over time. Do NOT use spatial patterns or model-vs-observed comparisons.\n"
            "(d) Data-quality limitation involving the contaminant, e.g. detection limit or reporting limit too high, DL not meeting permit requirements, or insufficient data to verify contaminant presence.\n"
            "(e) Contaminant identified as a parameter of interest.\n\n"

            "Important exclusions:\n"
            "IGNORE tables, figure captions, header blocks, site summaries, analyte lists, or OCR fragments with short broken lines even if they contain values. " #added more exclusion cases
            "Only use narrative sentences that explicitly describe a concern.\n"
            "Do NOT flag mentions that only discuss detectability, e.g. below detection limit, near detection limit, detected, method DL/RL, blanks, or holding times, "
            "unless the text explicitly says this limits interpretation or compliance.\n"
            "Exclude contaminants described as low risk for the receiving environment in the chunk.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output \"metal\" or \"metals\" or \"total metal\" or \"total metals\".\n" # stricter rule on metals
            "- If specific contaminants are listed, output one object PER named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U. Spell out contaminant names.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" when the contaminant is identified as a parameter of interest and no other concern_type applies.\n"
            "- Use \"data-quality limitation\" only when the limitation is tied to a specific contaminant.\n\n"

            "Mapping rules:\n"
            "- \"greater than a limit\", \">\", or \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
            "- \"above a range\" such as baseline or reference range, without a specific regulatory limit => \"elevated levels\".\n"
            "- Detection/reporting limit issues tied to a specific contaminant => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline or permit is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

#good option 2
class ContaminantMentions_gpt_oss_2(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a concern in this chunk.\n\n"

            "Only extract a contaminant if the chunk EXPLICITLY states one of these:\n"
            "(a) exceedance or non-compliance with a guideline, standard, permit, trigger, or limit;\n"
            "(b) elevated/problematic levels, including approaching a guideline or clearly above baseline/reference range;\n"
            "(c) an increasing or decreasing temporal trend for that contaminant;\n"
            "(d) a contaminant-specific data-quality limitation that limits interpretation or compliance assessment;\n"
            "(e) the text explicitly says the contaminant is a parameter of interest.\n\n"

            "Very important abstain rules:\n"
            "- If the chunk is mainly a table, site summary, analyte list, bullet list of parameters, header block, figure caption, or OCR fragment, return [].\n"
            "- Do NOT extract from rows or lists such as 'parameters assessed', 'permitted parameters', 'sampling requirements', or monitoring inventories.\n"
            "- Do NOT extract relative comparisons alone, such as 'highest', 'lower', 'greater than other sites', or 'varied by rock type', unless the text explicitly frames this as elevated/problematic or tied to a guideline/baseline/reference range.\n"
            "- Do NOT flag mentions that only discuss detectability, below detection limit, detection/reporting limits, blanks, holding times, or laboratory handling, unless the text explicitly says this limits interpretation or compliance for a specific contaminant.\n"
            "- Do NOT treat sample contamination examples (e.g. bird faeces, dead birds, overflow, debris) as contaminants.\n"
            "- Do not consider pH, turbidity, dissolved oxygen, bird faeces, dead birds, total organic carbon, dissolved organic carbon as contaminants.\n"
            "- Exclude contaminants explicitly described as low risk / not of concern / not considered further in the receiving environment.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            "Mapping rules:\n"
            "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            "- increasing over time => \"increasing trend\".\n"
            "- decreasing over time => \"decreasing trend\".\n"
            "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- If there is no full narrative sentence supporting the concern, return [].\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

# good option3
class ContaminantMentions_gpt_oss_3(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a concern in this chunk.\n\n"

            "Only extract a contaminant if the chunk EXPLICITLY states one of these:\n"
            "(a) exceedance or non-compliance with a guideline, standard, permit, trigger, or limit;\n"
            "(b) elevated/problematic levels, including approaching a guideline (e.g., > 80\% guideline) or clearly above baseline/reference range;\n" # added 80% guideline
            "(c) an increasing or decreasing temporal trend for that contaminant;\n"
            "(d) a contaminant-specific data-quality limitation that limits interpretation or compliance assessment;\n"
            "(e) the text explicitly says the contaminant is a parameter of interest.\n\n"

            "Very important abstain rules:\n"
            "- If the chunk is mainly a table, site summary, analyte list, bullet list of parameters, header block, figure caption, or OCR fragment, return [].\n" # possible future improvement: make this a bit less strict
            "- Do NOT extract from rows or lists such as 'parameters assessed', 'permitted parameters', 'sampling requirements', or monitoring inventories.\n"
            "- Do NOT extract relative comparisons alone, such as 'highest', 'lower', 'greater than other sites', or 'varied by rock type', unless the text explicitly frames this as elevated/problematic or tied to a guideline/baseline/reference range.\n"
            "- Do NOT flag mentions that only discuss detectability, below detection limit, detection/reporting limits, blanks, holding times, or laboratory handling, unless the text explicitly says this limits interpretation or compliance for a specific contaminant.\n"
            "- Do NOT treat sample contamination examples (e.g. bird faeces, dead birds, overflow, debris) as contaminants.\n"
            "- Do not consider pH, turbidity, dissolved oxygen, bird faeces, dead birds, total organic carbon, dissolved organic carbon as contaminants.\n"
            "- Exclude contaminants explicitly described as low risk / not of concern / not considered further in the receiving environment.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n" # removed other

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            "Mapping rules:\n"
            "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            "- increasing over time => \"increasing trend\".\n"
            "- decreasing over time => \"decreasing trend\".\n"
            "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- If there is no full narrative sentence supporting the concern, return [].\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

# option 4: illustration that changing a few words can make the signature less strict and create a lot of FPs (changes are compared to option 1)
class ContaminantMentions_gpt_oss_4(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

            "A contaminant mention is a CONCERN if the text explicitly indicates at least one of the following:\n"
            "(a) Exceedance / non-compliance: exceeds, greater than, above guideline, standard, limit, or permit; non-compliance.\n"
            "(b) Elevated / near-threshold: elevated, high, problematic, near guideline, >80% of guideline, or above baseline/reference range.\n"
            "(c) Temporal trend: increasing or decreasing over time. Do NOT use spatial patterns or model-vs-observed comparisons.\n"
            "(d) Data-quality limitation involving the contaminant, e.g. detection limit or reporting limit too high, DL not meeting permit requirements, or insufficient data to verify contaminant presence.\n"
            "(e) Contaminant identified as a parameter of interest.\n\n"

            "Important exclusions:\n"
            "IGNORE tables, figure captions, header blocks, or site summaries even if they contain values. " #made this option less strict
            "Only use narrative sentences that explicitly describe a concern.\n"
            "Do NOT flag mentions that only discuss detectability, e.g. below detection limit, near detection limit, detected, method DL/RL, blanks, or holding times, "
            "unless the text explicitly says this limits interpretation or compliance.\n"
            "Exclude contaminants described as low risk for the receiving environment in the chunk.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output \"metal\" or \"metals\" or \"total metal\" or \"total metals\".\n"
            "- If specific contaminants are listed, output one object PER named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U. Spell out contaminant names.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" when the contaminant is identified as a parameter of interest and no other concern_type applies.\n"
            "- Use \"data-quality limitation\" only when the limitation is tied to a specific contaminant.\n\n"

            "Mapping rules:\n"
            "- \"greater than a limit\", \">\", or \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
            "- \"above a range\" such as baseline or reference range, without a specific regulatory limit => \"elevated levels\".\n"
            "- Detection/reporting limit issues tied to a specific contaminant => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline or permit is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )


# option 5: another worse option, with a bit more change (when compared to option 1)
class ContaminantMentions_gpt_oss_5(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a CONCERN in this chunk.\n\n"

            "A contaminant mention is a CONCERN if the text explicitly indicates at least one of the following:\n"
            "(a) Exceedance / non-compliance: exceeds, greater than, above guideline, standard, limit, or permit; non-compliance.\n"
            "(b) Elevated / near-threshold: elevated, high, problematic, near guideline, >80% of guideline, or above baseline/reference range.\n"
            "(c) Temporal trend: increasing or decreasing over time. Do NOT use spatial patterns or model-vs-observed comparisons.\n"
            "(d) Data-quality limitation involving the contaminant, e.g. detection limit or reporting limit too high, DL not meeting permit requirements, or insufficient data to verify contaminant presence.\n"
            "(e) Contaminant identified as a parameter of interest.\n\n"

            "Important exclusions:\n"
            "IGNORE tables, figure captions, and header blocks even if they contain values. " # made the exclusion less strict
            "Only use narrative sentences that explicitly describe a concern.\n"
            "Do NOT flag mentions that only discuss detectability, e.g. below detection limit, near detection limit, detected, method DL/RL, blanks, or holding times, "
            "unless the text explicitly says this limits interpretation or compliance.\n"
            "Exclude contaminants described as low risk for the receiving environment in the chunk. \n"
            "Do NOT treat pH, temperature, conductivity, turbidity, hardness, alkalinity, or similar water-quality indicators as contaminants.\n\n" # added this to avoid getting pH and TSS

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output \"metal\" or \"metals\" or \"total metal\" or \"total metals\".\n"
            "- If specific contaminants are listed, output one object PER named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U. Spell out contaminant names.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n\n"

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" when the contaminant is identified as a parameter of interest and no other concern_type applies.\n"
            "- Use \"data-quality limitation\" only when the limitation is tied to a specific contaminant.\n"
            
            "Mapping rules:\n"
            "- \"greater than a limit\", \">\", or \"exceeds\" => \"exceedance of guideline or regulatory limit\".\n"
            "- \"above a range\" such as baseline or reference range, without a specific regulatory limit => \"elevated levels\".\n"
            "- Detection/reporting limit issues tied to a specific contaminant => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE full sentence copied verbatim from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If exceedance/elevated levels and a specific guideline or permit is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )

# SEEMS BEST ON TRAIN SET AS OF 3/12/2026 option 6: uses option 3 as a base but is slightly less strict about table text etc so we include more of the full descriptive sentences in lists or near tables/figures
class ContaminantMentions_gpt_oss_6(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract up to 14 contaminant mentions that are discussed as a concern in this chunk.\n\n"

            "Only extract a contaminant if the chunk EXPLICITLY states one of these:\n"
            "(a) exceedance or non-compliance with a guideline, standard, permit, trigger, or limit;\n"
            "(b) elevated/problematic levels, including approaching a guideline (e.g., > 80\% guideline) or clearly above baseline/reference range;\n"
            "(c) an increasing or decreasing temporal trend for that contaminant;\n"
            "(d) a contaminant-specific data-quality limitation that limits interpretation or compliance assessment;\n"
            "(e) the text explicitly says the contaminant is a parameter of interest.\n\n"

            "Very important abstain rules:\n"
            "- Do NOT extract contaminants from summary tables, row entries, or column-based trend listings, even if columns are labeled “significant increasing temporal trends” or “significant decreasing temporal trends.” Only extract when the chunk contains narrative prose explicitly discussing the contaminant as a concern.\n" # made this a bit less strict
            "- Do NOT extract from rows or lists such as 'parameters assessed', 'permitted parameters', 'sampling requirements', or monitoring inventories.\n"
            "- Do NOT extract relative comparisons alone, such as 'highest', 'lower', 'greater than other sites', or 'varied by rock type', unless the text explicitly frames this as elevated/problematic or tied to a guideline/baseline/reference range.\n"
            "- Do NOT flag mentions that only discuss detectability, below detection limit, detection/reporting limits, blanks, holding times, or laboratory handling, unless the text explicitly says this limits interpretation or compliance for a specific contaminant.\n"
            "- Do NOT treat sample contamination examples (e.g. bird faeces, dead birds, overflow, debris) as contaminants.\n"
            "- Do not consider pH, turbidity, dissolved oxygen, bird faeces, dead birds, total organic carbon, dissolved organic carbon as contaminants.\n"
            "- Exclude contaminants explicitly described as low risk / not of concern / not considered further in the receiving environment.\n\n"

            "CRITICAL:\n"
            "- Avoid generic group terms.\n"
            "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            "Allowed concern_type values (use EXACTLY one of these strings):\n"
            "- \"exceedance of guideline or regulatory limit\"\n"
            "- \"elevated levels\"\n"
            "- \"increasing trend\"\n"
            "- \"decreasing trend\"\n"
            "- \"parameter of interest\"\n"
            "- \"data-quality limitation\"\n" # removed other

            "How to use concern_type:\n"
            "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            "Mapping rules:\n"
            "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            "- increasing over time => \"increasing trend\".\n"
            "- decreasing over time => \"decreasing trend\".\n"
            "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"contaminant\": \"<string>\",\n"
            "  \"concern_type\": \"<one allowed value above>\",\n"
            "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

            "Rules:\n"
            "- Evidence must be verbatim.\n"
            "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            "- If there is no full narrative sentence supporting the concern, return [].\n"
            "- Do NOT invent limits, locations, or values.\n"
            "- If none, return []."
        )
    )



############################## PASS 2 #######################
import dspy

class ExtractChunkMentions1(dspy.Signature):
    """
    Extract contamination mentions from one chunk.

    Inputs:
    - contaminant: target contaminant
    - concern_type: target concern type
    - pdf_name: source pdf name
    - year_hint: report year or known year to help extraction
    - text: chunk text

    Output:
    - mentions_json: JSON array. Return [] if no valid mention.

    For each mention, return:
    - site_name
    - measurement_names
    - year_of_measurement
    - month_of_measurement
    - date_details
    - location_of_concern
    - source_context
    - seasonality
    - seepage_concentration
    - other_concentration
    - notes

    Allowed location_of_concern:
    - tailings
    - waste rock
    - creek or river or lake
    - vegetation
    - seepage
    - pond inlet
    - monitoring well
    - permitted discharge site
    - pit lake
    - animal samples
    - unknown
    - not applicable

    Allowed source_context:
    - downstream of tailings
    - downstream of waste rock
    - downstream of both tailings and waste rock
    - downstream of unspecified mine influence
    - unknown
    - not applicable

    Allowed year_of_measurement:
    - 2000 to 2026
    - several years (specify below)
    - Unknown

    Allowed month_of_measurement:
    - January to December
    - Several months (specify)
    - Unknown

    Allowed seasonality values:
    - concern linked to freshet
    - concern associated with spring
    - concern associated with summer
    - concern associated with fall
    - concern associated with winter
    - existing but unknown seasonality

    Rules:
    - Include full site_name if present, e.g. "Site 306 – Witches Brook ..."
    - Include any associated site name from the chunk.
    - measurement_names should be a list, e.g. ["total molybdenum", "dissolved molybdenum"].
    - If location is unclear, use "unknown".
    - If source context is unclear, use "unknown".
    - If source context does not apply, use "not applicable".
    - If several years are mentioned, use "several years (specify below)" and put the period in date_details.
    - seasonality should be a list.
    - Do not guess missing site identity.
    """
    contaminant = dspy.InputField()
    concern_type = dspy.InputField()
    pdf_name = dspy.InputField()
    year_hint = dspy.InputField()
    text = dspy.InputField()
    mentions_json = dspy.OutputField()


class ExtractChunkMentions2(dspy.Signature):
    contaminant: str = dspy.InputField(
        desc="Target contaminant name for this example, e.g. molybdenum."
    )
    concern_type: str = dspy.InputField(
        desc="Target concern type for this example, e.g. increasing trend, elevated levels, parameter of interest."
    )
    pdf_name: str = dspy.InputField(
        desc="Source PDF name."
    )
    year_hint: str = dspy.InputField(
        desc="Report year or best year hint from metadata, if available."
    )
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract the pass-2 annotation object(s) for the given contaminant and concern_type from this chunk.\n"
            "Return up to 6 objects. Usually return 0 or 1. Return [] if the chunk does not support the target contaminant + concern_type.\n\n"

            "Important scope rules:\n"
            "- Only extract mentions for the provided contaminant.\n"
            "- Only extract mentions matching the provided concern_type.\n"
            "- Do NOT output contaminant or concern_type fields; they are already given as input.\n"
            "- Use only information explicitly supported by the chunk.\n"
            "- If location_of_concern or source_context is unclear, use the allowed value \"unknown\".\n"
            "- If source_context does not apply because the concern is at the source itself, use \"not applicable\".\n\n"

            "Very important abstain rules:\n"
            "- Do NOT invent site identities, site names, months, years, concentrations, seasonality, or source context.\n"
            "- Do NOT infer a specific site from nearby text unless the chunk explicitly ties the target contaminant + concern_type to that site.\n"
            "- Do NOT convert vague area-level statements into site-specific annotations.\n"
            "- If the chunk is only an area-level parameter-of-interest summary with no site, you may still extract, but set site_name to empty string and use unknown where needed.\n"
            "- Do NOT output extra keys.\n\n"

            "Allowed location_of_concern values (use EXACTLY one):\n"
            "- \"tailings\"\n"
            "- \"waste rock\"\n"
            "- \"creek or river or lake\"\n"
            "- \"vegetation\"\n"
            "- \"seepage\"\n"
            "- \"pond inlet\"\n"
            "- \"monitoring well\"\n"
            "- \"permitted discharge site\"\n"
            "- \"pit lake\"\n"
            "- \"animal samples\"\n"
            "- \"unknown\"\n"
            "- \"not applicable\"\n\n"

            "Allowed source_context values (use EXACTLY one):\n"
            "- \"downstream of tailings\"\n"
            "- \"downstream of waste rock\"\n"
            "- \"downstream of both tailings and waste rock\"\n"
            "- \"downstream of unspecified mine influence\"\n"
            "- \"upstream of mine influence / reference site\"\n"
            "- \"unknown\"\n"
            "- \"not applicable\"\n\n"

            "Allowed year_of_measurement values (use EXACTLY one):\n"
            "- \"2000\" to \"2026\"\n"
            "- \"several years (specify below)\"\n"
            "- \"Unknown\"\n\n"

            "Allowed month_of_measurement values (use EXACTLY one):\n"
            "- \"January\", \"February\", \"March\", \"April\", \"May\", \"June\", \"July\", \"August\", \"September\", \"October\", \"November\", \"December\"\n"
            "- \"Several months (specify)\"\n"
            "- \"Unknown\"\n\n"

            "Allowed seasonality values (zero or more from this list):\n"
            "- \"concern linked to freshet\"\n"
            "- \"concern associated with spring\"\n"
            "- \"concern associated with summer\"\n"
            "- \"concern associated with fall\"\n"
            "- \"concern associated with winter\"\n"
            "- \"existing but unknown seasonality\"\n\n"

            "Field rules:\n"
            "- site_name: copy the most complete verbatim site descriptor from the chunk whenever available. Prefer the full literal form, e.g. \"HVC Site 320 (Highmont Creek below Waste Dumps)\" rather than just \"HVC Site 320\". If both a site number and a descriptive name appear together, include both in one verbatim string. If absent, use [].\n" # including as much info for RAG query when location or source context is unknown
            "- measurement_names: list of literal measurement names tied to the contaminant in the chunk, e.g. [\"total molybdenum\"] or [\"dissolved copper\", \"total copper\"]. If absent, use [].\n"
            "- year_of_measurement: use the explicit year if stated; else use year_hint only when clearly appropriate; else \"Unknown\". For trends over a range, use \"several years (specify below)\".\n"
            "- month_of_measurement: use explicit month only; else \"Unknown\". If multiple months are explicit, use \"Several months (specify)\" and put details in date_details.\n"
            "- date_details: use for year ranges, multi-month notes, substitutions like 'June missed, sampled in July', or similar. Else use \"\".\n"
            "- seasonality: output a JSON list. If none, use [].\n"
            "- seepage_concentration: only for a concentration explicitly given for seepage. Else \"\".\n"
            "- other_concentration: any other explicit concentration for the target contaminant. Else \"\".\n"
            "- notes: short note only when needed to explain uncertainty or an important labeling choice. Else \"\".\n\n"

            "Location mapping hints:\n"
            "- inlet / inlet channel => \"pond inlet\"\n"
            "- seepage pond / seepage reclaim pond / saddle dam seepage / tailings seepage => \"seepage\"\n"
            "- tailings pond / TSF water / supernatant => \"tailings\"\n"
            "- waste dump / waste rock dump / rock dump => \"waste rock\"\n"
            "- creek / brook / river / lake => \"creek or river or lake\"\n"
            "- pit / pit lake => \"pit lake\"\n"
            "- monitoring well / MW => \"monitoring well\"\n"
            "- plants / leaves / foliage / soapberry / riparian plants => \"vegetation\"\n"
            "- animal tissue / animal samples => \"animal samples\"\n\n"

            "Schema (exact keys only):\n"
            "[{\n"
            "  \"site_name\": \"<string>\",\n"
            "  \"measurement_names\": [\"<string>\"],\n"
            "  \"year_of_measurement\": \"<allowed value>\",\n"
            "  \"month_of_measurement\": \"<allowed value>\",\n"
            "  \"date_details\": \"<string>\",\n"
            "  \"location_of_concern\": \"<allowed value>\",\n"
            "  \"source_context\": \"<allowed value>\",\n"
            "  \"seasonality\": [\"<allowed value>\"],\n"
            "  \"seepage_concentration\": \"<string>\",\n"
            "  \"other_concentration\": \"<string>\",\n"
            "  \"notes\": \"<string>\"\n"
            "}]\n\n"

            "Rules:\n"
            "- Return only valid JSON.\n"
            "- Use exactly the keys above.\n"
            "- Do not output null. Use \"\", [], \"Unknown\", \"unknown\", or \"not applicable\" as appropriate.\n"
            "- If the chunk does not support the target contaminant + concern_type, return []."
        )
    )


class ClassifySiteFromRAG(dspy.Signature):
    """
    Classify one site using only retrieved background text.

    Inputs:
    - site_name: target site name from first pass
    - year_hint: report year or known year
    - retrieved_text: small RAG context for that site

    Output:
    - result_json: JSON object with:
      - site_name
      - location_of_concern
      - source_context
      - notes

    Allowed location_of_concern:
    - tailings
    - waste rock
    - creek or river or lake
    - vegetation
    - seepage
    - pond inlet
    - monitoring well
    - permitted discharge site
    - pit lake
    - animal samples
    - unknown
    - not applicable

    Allowed source_context:
    - downstream of tailings
    - downstream of waste rock
    - downstream of both tailings and waste rock
    - downstream of unspecified mine influence
    - unknown
    - not applicable

    Rules:
    - Use only retrieved_text.
    - If unclear, return "unknown".
    - Do not guess.
    """
    site_name = dspy.InputField()
    year_hint = dspy.InputField()
    retrieved_text = dspy.InputField()
    result_json = dspy.OutputField()


############ PASS 2 SIGNATURE AFTER FULL LABELLING OF 250 CHUNKS
# manual signature based on pass1 sign6 as inspo
class pass2_signature1(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_name\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick from the following options: dissolved; total; total and dissolved; in tissue/vegetation; in sediment; unknown>\",\n"
            "  \"location_of_concern\": \"<if location of the concern is explicitely given in the chunk, pick from the following options: tailings; waste rock / waste dumps; vegetation; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; plant site / pit site; animal samples; dust/soil; unknown; not applicable>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonylity. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatime from the chunk. include full names>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitely identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

        )
    )

############ PASS 2 SIGNATURE AFTER FULL LABELLING OF 250 CHUNKS
# manual signature based on pass1 sign6 as inspo
class pass2_signature2(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_name\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick from the following options: dissolved; total; total and dissolved; in tissue/vegetation; in sediment; unknown>\",\n"
            "  \"location_of_concern\": \"<if location of the concern is explicitely given in the chunk, pick from the following options: tailings; waste rock / waste dumps; creek or river or lake; vegetation; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; plant site / pit site; animal samples; dust/soil; unknown; not applicable>\",\n"
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonylity. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatime from the chunk. include full names>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitely identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>\n"
            "}]\n\n"

        )
    )

            # "Rules:\n"

            # "- Do NOT invent limits, locations, or values.\n"
            # "- If none, return []."
            # "- Only extract a detail if the chunk EXPLICITLY states the detail\n"



            # "CRITICAL:\n"
            # "- Avoid generic group terms.\n"
            # "- Do NOT output 'metal', 'metals', 'total metal', or 'total metals'.\n"
            # "- If specific contaminants are listed in a valid narrative sentence, output one object per named contaminant.\n"
            # "- Do NOT output chemical symbols such as Fe, Cu, As, or U as the contaminant name; spell out the contaminant name.\n\n"

            # "Allowed concern_type values (use EXACTLY one of these strings):\n"
            # "- \"exceedance of guideline or regulatory limit\"\n"
            # "- \"elevated levels\"\n"
            # "- \"increasing trend\"\n"
            # "- \"decreasing trend\"\n"
            # "- \"parameter of interest\"\n"
            # "- \"data-quality limitation\"\n" # removed other

            # "How to use concern_type:\n"
            # "- Use \"parameter of interest\" ONLY when the text explicitly says 'parameter of interest', 'identified as a parameter of interest', or equivalent.\n"
            # "- Use \"data-quality limitation\" ONLY when the limitation is tied to a specific contaminant and explicitly limits interpretation or compliance assessment.\n"
            
            # "Mapping rules:\n"
            # "- exceeds / greater than / above limit / non-compliance => \"exceedance of guideline or regulatory limit\".\n"
            # "- approaching guideline / elevated / above baseline or reference range => \"elevated levels\".\n"
            # "- increasing over time => \"increasing trend\".\n"
            # "- decreasing over time => \"decreasing trend\".\n"
            # "- elevated DL/RL that prevents interpretation or compliance assessment => \"data-quality limitation\".\n\n"

            # "Schema (exact keys):\n"
            # "[{\n"
            # "  \"contaminant\": \"<string>\",\n"
            # "  \"concern_type\": \"<one allowed value above>\",\n"
            # "  \"evidence\": \"<ONE verbatim sentence from the text that supports the concern and includes the contaminant>\",\n"
            # "  \"context\": \"<ONE short sentence paraphrase explaining why this is a concern>\",\n"
            # "  \"limit_exceeded\": \"<If a specific guideline, permit, or trigger is named, put it here; else empty string>\",\n"
            # "  \"confidence\": <number between 0 and 1>\n"
            # "}]\n\n"

            # "Rules:\n"
            # "- Evidence must be verbatim.\n"
            # "- Evidence must include the contaminant phrase, either spelled out or abbreviated in the source text.\n"
            # "- If there is no full narrative sentence supporting the concern, return [].\n"
            # "- Do NOT invent limits, locations, or values.\n"
            # "- If none, return []."
    #     )
    # )

# manual signature based on pass1 sign6 as inspo
class pass2_signature3(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown, not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitely given in the chunk, pick the sample medium from the following options: sediemnt; animal tissue; vegetation; water; soil/dust; unknown, not applicable>\",\n"
            "  \"environment_or_facilty_location\": \"<if location of the concern (in environment or at facility) is explicitely given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown; not applicable>\",\n"
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonylity. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatime from the chunk. include full names>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitely identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": \"<number between 0 and 1>\",\n"
            "  \"evidence \" : \"<short text providing context on the reasoning.>\n"
            "}]\n\n"

        )
    )

# manual signature based on pass1 sign6 as inspo
class pass2_signature4(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown; not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the sample medium from the following options: sediment; animal tissue; vegetation / plant tissue; water; soil / dust; unknown; not applicable>\",\n"
            "  \"environment_or_facility_location\": \"<if location of the concern (in environment or at facility) is explicitly given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown / needs RAG; not applicable>\",\n"
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown / needs RAG; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality; unknown; not applicable>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonality. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\",\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatim from the chunk. include full names>\",\n"
            "  \"rag_query_location\": \"<best short query to resolve location/source context with RAG. Prefer descriptive site names plus site code when available. Do not include contaminant unless useful.>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitly identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May, June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": \"<number between 0 and 1>\",\n"
            "  \"evidence\" : \"<short text providing context on the reasoning.>\"\n"
            "}]\n\n"

            "Important rules: "
            "Do not use a nearby site heading as evidence unless the contaminant and concern_type are explicitly stated under that exact site. If a broad area-level contaminant list is followed by a specific site heading, keep the broad area as the location in concern_location_name and set environment_or_facility_location to 'unknown / needs RAG'."
            "If only a broad area name or monitoring area is given, do not infer a specific environment/facility class. Use 'unknown / needs RAG' in environment_or_facility_location and source_context."

        )
    )

# manual more edits to be stricter and fix a few typos (adding important rules). was already performing quite well except for years and context
class pass2_signature5(dspy.Signature):
    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )
    year_chunk: int = dspy.InputField(
        desc="Year corresponding to the report the chunk text is taken from")
    contaminant : str = dspy.InputField(desc= "contaminant of concern identified from the chunk text")
    concern_type : str = dspy.InputField(desc= "type of concern linked to the contaminant identified from the chunk text")

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array. No markdown. No commentary. Use double quotes only.\n\n"

            "Goal:\n"
            "Extract details about the concern with the type concern_type for contaminant from this chunk.\n\n"

            "Schema (exact keys):\n"
            "[{\n"
            "  \"measurement_type\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the analytical form from the following options: dissolved; total; total and dissolved; unknown; not applicable>\",\n"
            "  \"sample_medium\": \"<if the measurement referenced to characterize the concern is explicitly given in the chunk, pick the sample medium from the following options: sediment; animal tissue; vegetation / plant tissue; water; soil / dust; unknown; not applicable>\",\n"
            "  \"environment_or_facility_location\": \"<if location of the concern (in environment or at facility) is explicitly given in the chunk, pick from the following options: tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; groundwater / monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown / needs RAG; not applicable>\",\n"  # specify here that "seepage" also includes seepage reclamation pond
            "  \"source_context\": \"<if contaminant source or mine influence can be inferred, pick from the following: downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown / needs RAG; not applicable. Upstream or downstream influence can be picked only if contaminant is present in liquid (e.g.in creek)>\",\n"
            "  \"seasonality\": \"<if concern is linked to seasonal changes, pick from the following: linked to freshet; other seasonality; unknown; not applicable>\",\n"
            "  \"other_seasonality\": \"<if Other seasonality is picked above, describe is one sentence the seasonality. Leave empty if seasonality is only linked to a measurement date without recurrent annual pattern.>\",\n"
            "  \"seepage_concentration\": \"<seepage concentration with unit. If concern is linked to a measured seepage concentration for the contaminant>\",\n"
            "  \"other_concentration\": \"<other concentration with unit and location. If concern is linked to a measured concentration other than seepage concentration for the contaminant>\",\n"
            "  \"concern_location_name\": \"<string with exact location or site name associated with the concern, taken verbatim from the chunk. include full names>\",\n"
            "  \"rag_query_location\": \"<best short query to resolve location/source context with RAG. Use only site names, site codes, area names, and location descriptors explicitly present in the chunk. Prefer the richest location phrase available. Do not include contaminant names, concentration words, trend words, exceedance words, WQG words, or years unless they are part of the location name. If only a site code is present, use only that site code. If no location is present, leave empty.>\",\n"
            "  \"year_of_concern\": \"<one integer between 1950 and 2026, or pick from the following options: several years; unknown. If the date is not explicitly identified in the chunk but it seems obvious that year_chunk, then pick year_chunk>\",\n"
            "  \"month_of_concern\": \"<month(s) of concern. pick up to 12 months from: January; February; March; April; May; June; July; August; September; October; November; December; unknown>\",\n"
            "  \"date_details\": \"<add date range or explain the several dates if several dates picked in year_of_concern>\",\n"
            "  \"confidence\": <number between 0 and 1>,\n"
            "  \"context\" : \"<short text providing context on the reasoning.>\"\n"
            "}]\n\n"

            "Important rules: "
            "Do not use a nearby site heading as evidence unless the contaminant and concern_type are explicitly stated under that exact site. If a broad area-level contaminant list is followed by a specific site heading, keep the broad area as the location in concern_location_name and set environment_or_facility_location to 'unknown / needs RAG'."
            "If only a broad area name or monitoring area is given, do not infer a specific environment/facility class. Use 'unknown / needs RAG' in environment_or_facility_location and source_context."
            "Do not assign a location or other concern details from a heading, area, or site that appears after the sentence containing the requested contaminant and concern_type, unless the same contaminant and concern_type are repeated under that heading.\n"
            "Use source_context = 'near mine influence' only when the chunk explicitly says near the mine, close to the active mine boundary, mine-influenced, affected by mine influence, or compares near-mine and away/reference locations. Do not use 'near mine influence' just because the sample is from a mine facility.\n"
            "Use exactly the schema keys and exactly one of the allowed class values for categorical fields. Do not invent, combine, or modify class values.\n"
        )
    )

# 7/2/2026 - after adding the new categories and splitting some. and after relabeling accordingly
import dspy


class pass2_signature6(dspy.Signature):
    """
    Extract exactly one annotation for the requested contaminant and concern type
    using only the supplied PDF chunk.

    GENERAL
    - Do not combine information from different chunks.
    - Extract details only for the requested contaminant and concern_type.
    - Do not transfer dates, locations, concentrations, or modifiers from an
      unrelated contaminant, site, heading, or event.
    - A heading may be used only when the target concern clearly belongs under it.
    - If a broad area-level list is followed by a specific site heading, do not
      assign the broad concern to that site.

    MEASUREMENT TYPE
    - Do not assume "total" or "dissolved" when neither is stated.
    - Propagate "total" or "dissolved" across a coordinated contaminant list only
      when the grammatical grouping is unambiguous.
    - Stop propagation when a contrasting modifier begins a new group.
    - If the same contaminant is explicitly reported as both total and dissolved,
      use "total and dissolved".
    - Use "not applicable" for sediment, tissue, vegetation, soil, and dust samples.
    - Use "not applicable" when total/dissolved is not a meaningful analytical
      distinction, including nitrate, nitrite, ammonia, sulphate, dissolved oxygen,
      hardness, TSS, BOD, and total coliform.
    - TKN counts as "total".

    SAMPLE MEDIUM
    - Use the medium in which the target concern was measured, not a nearby medium
      discussed as a possible source.
    - Usually use "water" for water-quality monitoring, concentrations in mg/L,
      wells, seepage, ponds, creeks, lakes, or comparison with aquatic-life,
      drinking-water, or wildlife water-quality guidelines.
    - Monitoring may be treated as water unless the chunk indicates sediment,
      tissue, vegetation, soil, or dust.
    - Explicit evidence for another medium overrides these defaults.

    ENVIRONMENT OR FACILITY LOCATION
    - Use the place where the target concern was observed.
    - "seepage" includes seepage, seepage ponds, and seepage reclaim ponds.
    - Use "pond inlet" only when an inlet is explicit.
    - Use "permitted discharge site" only for an actual discharge point, not merely
      because a monitoring site is permitted.
    - Use "broad plant site / pit site" for mine dust-source sampling locations.
    - Do not use "broad plant site / pit site" merely because a location is near
      the mine.
    - If only a broad area or a group containing mixed site types is given, use
      "unknown / needs RAG".

    SOURCE CONTEXT / MINE INFLUENCE
    - Use a downstream category only for contaminants present in liquid water.
    - If the target is explicitly in the receiving environment, use
      "downstream of unspecified mine influence" unless a specific source is given.
    - Use "near mine influence" when the chunk indicates possible or confirmed mine
      influence, including wording such as "possibly influenced by THVCP mining
      activities".
    - Use "near mine influence" for mine dust sampling.
    - Do not use "near mine influence" merely because the sample is inside a mine
      facility.
    - Use "not applicable" for QA/QC problems, detection-limit problems, suspected
      sample contamination, or other data-quality limitations.
    - Use "not applicable" when the same concern collectively covers both receiving
      and reference sites.
    - Use "not applicable" when the concern is within the source facility itself
      and no upstream/downstream relationship is being described.
    - Otherwise use "unknown / needs RAG".

    SEASONALITY
    - A month or one-time observation does not establish seasonality.
    - Use "linked to freshet" only when the target concern is explicitly linked to
      freshet or snowmelt.
    - Use "other seasonality" only for an explicit recurring seasonal pattern or
      seasonal mechanism.
    - Use "unknown" when there is no clear recurring pattern.
    - Use "not applicable" for non-environmental or data-quality concerns.

    DATE
    - Use a specific year when it is explicitly linked to the target concern.
    - The report year may also be used when:
        1. year_chunk is explicitly written somewhere in the chunk; and
        2. it clearly frames the same current-year site, area, or monitoring summary.
    - year_chunk alone is not evidence.
    - Do not assume that "the monitoring period" means year_chunk.
    - Do not inherit year_chunk when the target is clearly a past or historical
      result unrelated to the current-year summary.
    - A cumulative trend identified in a clearly framed current-year summary may
      use that current year. Put any explicit trend period in date_details.
    - If only a multi-year period is supported and no current reporting year is
      established, use "several years".
    - Otherwise use "unknown".
    - A month must apply to the target contaminant, concern, and location.

    CONCENTRATIONS AND LOCATIONS
    - Extract concentrations only when they characterize the requested contaminant
      and concern.
    - Copy concern_location_name verbatim from the chunk.
    - For rag_query_location, use only explicit site names, site codes, area names,
      and location descriptors.
    """

    text: str = dspy.InputField(
        desc="Text from one PDF chunk."
    )

    year_chunk: int = dspy.InputField(
        desc="Report year. This is not evidence unless the same year appears in the chunk."
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc="""
Return only one valid JSON array containing exactly one object.
No markdown or commentary. Use double quotes.

[{
  "measurement_type": "<dissolved; total; total and dissolved; unknown; not applicable>",
  "sample_medium": "<sediment; animal tissue; vegetation / plant tissue; water; soil / dust; unknown; not applicable>",
  "environment_or_facility_location": "<tailings pond; waste rock / waste dumps; creek or river or lake; seepage; pond inlet; groundwater / monitoring well; permitted discharge site; pit lake; broad plant site / pit site; unknown / needs RAG; not applicable>",
  "source_context": "<downstream of tailings; downstream of pit lake; downstream of waste rock; downstream of both tailings and waste rock; downstream of unspecified mine influence; upstream of mine influence / reference site; near mine influence; away from mine influence; unknown / needs RAG; not applicable>",
  "seasonality": "<linked to freshet; other seasonality; unknown; not applicable>",
  "other_seasonality": "<one short sentence describing an explicit recurring pattern, otherwise empty>",
  "seepage_concentration": "<target contaminant seepage concentration with unit, otherwise empty>",
  "other_concentration": "<target contaminant concentration with unit and location, otherwise empty>",
  "concern_location_name": "<exact site or location name from the chunk, otherwise empty>",
  "rag_query_location": "<short location-only RAG query, otherwise empty>",
  "year_of_concern": "<integer from 1950 to 2026; several years; unknown>",
  "month_of_concern": "<one or more months separated by semicolons; unknown>",
  "date_details": "<explicit date range or temporal explanation, otherwise empty>",
  "confidence": <number from 0 to 1>,
  "context": "<one short sentence citing the evidence for the annotation>"
}]
"""
    )



class pass2_signature7(dspy.Signature):
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- Use source_context = 'downstream of waste rock' for locations "
            "explicitly below or downstream of waste dumps. Use "
            "'downstream of tailings' when receiving water is explicitly linked "
            "to tailings. Use 'upstream of mine influence / reference site' for "
            "explicit upstream or reference sites. Otherwise do not infer a "
            "specific source without evidence.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern; otherwise use 'unknown'.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"
        )
    )

class pass2_signature8(dspy.Signature): # add info on years and transferig 'total' or 'dissolved' accross puncutation. also added spefici cases from manual labelling notes (dust source, data quality concerns, concerns at both ref and receiving env)
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate"
            "sentences, or a new grammatical group of contaminants."
            "- Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. \n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- Use source_context = 'downstream of waste rock' for locations "
            "explicitly below or downstream of waste dumps. Use "
            "'downstream of tailings' when receiving water is explicitly linked "
            "to tailings. Use 'upstream of mine influence / reference site' for "
            "explicit upstream or reference sites. Otherwise do not infer a "
            "specific source without evidence.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )

class pass2_signature9(dspy.Signature): # further refinements to rules for propagating totla, dissolved. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- Use source_context = 'downstream of waste rock' for locations "
            "explicitly below or downstream of waste dumps. Use "
            "'downstream of tailings' when receiving water is explicitly linked "
            "to tailings. Use 'upstream of mine influence / reference site' for "
            "explicit upstream or reference sites. Otherwise do not infer a "
            "specific source without evidence.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )


class pass2_signature10(dspy.Signature): # add refinemenets to year to match labeling system. mostly remove small contradiciton when year of the report is also in the chunk. this is worse than signature9 so we revert back to signature9
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable when' the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- Use source_context = 'downstream of waste rock' for locations "
            "explicitly below or downstream of waste dumps. Use "
            "'downstream of tailings' when receiving water is explicitly linked "
            "to tailings. Use 'upstream of mine influence / reference site' for "
            "explicit upstream or reference sites. Otherwise do not infer a "
            "specific source without evidence.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year when it is directly stated for the target concern, "
            "or when the target concern is clearly part of a current-year monitoring "
            "summary and year_chunk is explicitly written elsewhere in the same chunk. "
            "The target sentence does not need to repeat the year.\n"

            "- Do not use year_chunk when the chunk discusses a historical result, "
            "a different event, or an explicitly multi-year concern.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )

class pass2_signature11(dspy.Signature): # minor improvement on year. using signature9 as a basis. reuslts are slightly worse than signature9
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- Use source_context = 'downstream of waste rock' for locations "
            "explicitly below or downstream of waste dumps. Use "
            "'downstream of tailings' when receiving water is explicitly linked "
            "to tailings. Use 'upstream of mine influence / reference site' for "
            "explicit upstream or reference sites. Otherwise do not infer a "
            "specific source without evidence.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- Never return a year range in year_of_concern. For an explicit range, "
            "use 'several years' and put the range in date_details.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )

class pass2_signature12(dspy.Signature): # again signature9 as basis, and add the obvious environment and context cases. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is where the concern was measured, "
            "not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs to "
            "'creek or river or lake'; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds to 'tailings pond'; waste dumps to "
            "'waste rock / waste dumps'; and pit lakes to 'pit lake'.\n"

            "- For source_context, use the explicit relationship stated in the chunk: "
            "'downstream of tailings', 'downstream of waste rock', "
            "'downstream of both tailings and waste rock', 'downstream of pit lake', "
            "or 'upstream of mine influence / reference site'. Use "
            "'downstream of unspecified mine influence' for an explicit receiving "
            "environment with no stated source. Otherwise use 'unknown / needs RAG'.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )

class pass2_signature13(dspy.Signature): # again signature9 as basis, and add the obvious environment only, not context. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of pit lake; '
            'downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is where the concern was measured, "
            "not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs to "
            "'creek or river or lake'; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds to 'tailings pond'; waste dumps to "
            "'waste rock / waste dumps'; and pit lakes to 'pit lake'.\n"

            "- Use source_context = 'downstream of waste rock' for locations "
            "explicitly below or downstream of waste dumps. Use "
            "'downstream of tailings' when receiving water is explicitly linked "
            "to tailings. Use 'upstream of mine influence / reference site' for "
            "explicit upstream or reference sites. Otherwise do not infer a "
            "specific source without evidence.\n"

            "- Use 'near mine influence' only when possible or confirmed mine "
            "influence is stated. Do not use it merely because the location is "
            "inside a mine facility.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )

class pass2_signature14(dspy.Signature): # signature13 as basis, consolidated source context categories, plusask to get the environment first and decide source context accordingy. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is where the concern was measured, "
            "not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs to "
            "'creek or river or lake'; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds to 'tailings pond'; waste dumps to "
            "'waste rock / waste dumps'; and pit lakes to 'pit lake'.\n"

            "- Determine environment_or_facility_location before assigning "
            "source_context. Classify where the target concern was measured, not the "
            "suspected source.\n"

            "- Use 'downstream of tailings' only when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from a "
            "tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- Use 'downstream of waste rock' only when the exact target location is "
            "explicitly linked to seepage, drainage, or runoff from a waste-rock dump "
            "or waste-rock facility.\n"

            "- Use 'downstream of unspecified mine influence' when the target location "
            "is explicitly downstream of or affected by mining, but tailings or waste "
            "rock is not clearly identified as the source. Also use it when several "
            "mine sources may contribute.\n"

            "- Use 'upstream of mine influence / reference site' for explicit upstream, "
            "background, control, or reference sites.\n"

            "- Use 'near mine influence' mainly for an explicitly on-site broad plant "
            "or pit location where no upstream or downstream relationship applies.\n"

            "- Use 'not applicable' for measurements inside the source facility itself "
            "or for QA/QC and data-quality concerns. If the relationship is merely "
            "unclear, use 'unknown / needs RAG'.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites, use source_context = 'not applicable' rather than "
            "choosing one mine-influence relationship.\n"
        )
    )

class pass2_signature15(dspy.Signature): # signature14 as basis, edit environment check more strictly. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is where the concern was measured, "
            "not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs to "
            "'creek or river or lake'; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds to 'tailings pond'; waste dumps to "
            "'waste rock / waste dumps'; and pit lakes to 'pit lake'.\n"

            "- First determine environment_or_facility_location: classify where "
            "the exact target concern was measured, not the suspected source. "
            "Then assign source_context based on that environment and its explicit "
            "relationship to mine influence.\n"

            "- For a creek, river, lake, groundwater or monitoring well, seepage, "
            "pond inlet, or permitted discharge site, assign a downstream label "
            "only when the exact target location is explicitly linked to the "
            "relevant mine source or to mine influence.\n"

            "- Use 'downstream of tailings' only when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from a "
            "tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- Use 'downstream of waste rock' only when the exact target location is "
            "explicitly linked to seepage, drainage, or runoff from a waste-rock dump "
            "or waste-rock facility.\n"

            "- Use 'downstream of unspecified mine influence' only when the exact "
            "target location is explicitly downstream of or affected by mining, but "
            "tailings or waste rock is not clearly identified as the source. Also use "
            "it when several mine sources may contribute. A contaminant trend, "
            "exceedance, or location within the mine area does not by itself establish "
            "downstream mine influence.\n"

            "- Use 'upstream of mine influence / reference site' for explicit upstream, "
            "background, control, or reference sites.\n"

            "- Use 'near mine influence' mainly for an explicitly on-site broad plant "
            "or pit location where no upstream or downstream relationship applies.\n"

            "- Use 'not applicable' for measurements inside the source facility itself "
            "or for QA/QC and data-quality concerns. If the relationship is merely "
            "unclear, use 'unknown / needs RAG'.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases:"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites and the exact target relationship cannot be separated, "
            "use source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n"
        )
    )

class pass2_signature16(dspy.Signature): # signature14 as basis again as signature15 made the perf worse, edit only a few lines for environment check more strictly. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is where the concern was measured, "
            "not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs to "
            "'creek or river or lake'; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds to 'tailings pond'; waste dumps to "
            "'waste rock / waste dumps'; and pit lakes to 'pit lake'.\n"

            "- First determine environment_or_facility_location: classify where "
            "the exact target concern was measured, not the suspected source. "
            "Then assign source_context based on that environment and its explicit "
            "relationship to mine influence.\n"

            "- For a creek, river, lake, groundwater or monitoring well, seepage, "
            "pond inlet, or permitted discharge site, assign a downstream label "
            "only when the exact target location is explicitly linked to the "
            "relevant mine source or to mine influence.\n"

            "- Use 'downstream of tailings' only when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from a "
            "tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- Use 'downstream of waste rock' only when the exact target location is "
            "explicitly linked to seepage, drainage, or runoff from a waste-rock dump "
            "or waste-rock facility.\n"

            "- Use 'downstream of unspecified mine influence' only when the exact "
            "target location is explicitly downstream of or affected by mining, but "
            "tailings or waste rock is not clearly identified as the source. Also use "
            "it when several mine sources may contribute. A contaminant trend, "
            "exceedance, or location within the mine area does not by itself establish "
            "downstream mine influence.\n"

            "- Use 'upstream of mine influence / reference site' for explicit upstream, "
            "background, control, or reference sites.\n"

            "- Use 'near mine influence' mainly for an explicitly on-site broad plant "
            "or pit location where no upstream or downstream relationship applies.\n"

            "- For measurements taken directly inside a tailings pond, waste-rock "
            "facility, or pit lake, use source_context = 'not applicable' unless the "
            "concern refers to a separate receiving-environment location. Also use "
            "'not applicable' for QA/QC and data-quality concerns. If the relationship "
            "is merely unclear, use 'unknown / needs RAG'.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases: \n"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites and the exact target relationship cannot be separated, "
            "use source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n"
        )
    )

class pass2_signature17(dspy.Signature): # signature14 as basis again as signature15 made the perf worse, edit only a few lines for environment check more strictly. 
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<tailings pond; waste rock / waste dumps; '
            'creek or river or lake; seepage; pond inlet; '
            'groundwater / monitoring well; permitted discharge site; '
            'pit lake; broad plant site / pit site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes sediments, TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is where the concern was measured, "
            "not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs to "
            "'creek or river or lake'; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds to 'tailings pond'; waste dumps to "
            "'waste rock / waste dumps'; and pit lakes to 'pit lake'.\n"

            "- First determine environment_or_facility_location: classify where "
            "the exact target concern was measured, not the suspected source. "
            "Then assign source_context based on that environment and its explicit "
            "relationship to mine influence.\n"

            "- For a creek, river, lake, groundwater or monitoring well, seepage, "
            "pond inlet, or permitted discharge site, assign a downstream label "
            "only when the exact target location is explicitly linked to the "
            "relevant mine source or to mine influence.\n"

            "- Use 'downstream of tailings' only when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from a "
            "tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- Use 'downstream of waste rock' only when the exact target location is "
            "explicitly linked to seepage, drainage, or runoff from a waste-rock dump "
            "or waste-rock facility.\n"

            "- Use 'downstream of unspecified mine influence' only when the exact "
            "target location is explicitly downstream of or affected by mining, but "
            "tailings or waste rock is not clearly identified as the source. Also use "
            "it when several mine sources may contribute. A contaminant trend, "
            "exceedance, or location within the mine area does not by itself establish "
            "downstream mine influence. Use if measurement location is described as 'receiving environment' with no further details linking the location to tailings or waste rock as discussed above.\n"

            "- Use 'upstream of mine influence / reference site' for explicit upstream, "
            "background, control, or reference sites.\n"

            "- Use 'near mine influence' mainly for an explicitly on-site broad plant "
            "or pit location where no upstream or downstream relationship applies.\n"

            "- For measurements taken directly inside a tailings pond, waste-rock "
            "facility, or pit lake, use source_context = 'not applicable' unless the "
            "concern refers to a separate receiving-environment location. Also use "
            "'not applicable' for QA/QC and data-quality concerns. If the relationship "
            "is merely unclear, use 'unknown / needs RAG'.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases: \n"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites and the exact target relationship cannot be separated, "
            "use source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n"
        )
    )

class pass2_signature18(dspy.Signature): # just to try in early August 2026, pdating mostly the environment_or_facility_location classes for more clarity (realized it might be needed when doing the human coding dictionary).
    """
    Extract details for one contaminant and concern type from one PDF chunk.
    Do not combine information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "Schema with exact keys:\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<sediment; animal tissue; vegetation / plant tissue; water; '
            'soil / dust; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<creek or river or lake; groundwater / monitoring well; '
            'seepage; tailings facility; waste rock / waste dumps; '
            'pit; permitted discharge site; broad plant site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'  

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            "Important rules:\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading. If only a broad "
            "area or mixed group of sites is given, use "
            "'unknown / needs RAG' for location and source_context.\n"

            "- For measurement_type, do not assume total or dissolved when "
            "neither is stated. If the target contaminant is explicitly "
            "reported as both, use 'total and dissolved'. A modifier such as "
            "'dissolved' may apply across a contaminant list only when the "
            "grammar clearly supports it. Do not transfer 'total' or 'dissolved' across punctuation, separate "
            "sentences, or a new grammatical group of contaminants. Commas "
            "within one coordinated list do not automatically end the modifier's scope. "
            "In a coordinated list such as 'total arsenic, chromium, copper, "
            "manganese, molybdenum, selenium, and uranium, and dissolved aluminum "
            "and iron', propagate 'total' through the first list until the explicit "
            "'dissolved' modifier begins the next group.\n"
            "Use 'unknown' when total versus dissolved would be meaningful for the "
            "target analyte but the analytical form is not stated. Use 'not applicable' "
            "only when the distinction is not meaningful for that analyte or sample medium. "
            "Use 'not applicable' when the parameter name includes sediments, TKN, TSS, total coliform, dissolved oxygen, BOD, nitrate, "
            "nitrite, ammonia, and sulphate.\n"

            "- For sample_medium, usually use 'water' for water-quality "
            "monitoring, concentrations in mg/L, wells, seepage, ponds, creeks, "
            "rivers, lakes, or comparison with aquatic-life or drinking-water "
            "guidelines. Explicit evidence for another medium overrides this.\n"

            "- environment_or_facility_location is the environmental or facility setting "
            "where the target sample or concern occurred, not the suspected source.\n"

            "- Map explicit rivers, creeks, brooks, lakes, and reservoirs, other than "
            "tailings ponds, pit lakes, and other mine site features, to "
            "'creek or river or lake'. Use this category for fish tissue too when the "
            "fish are found in a creek, river, lake, or reservoir; wells or groundwater to "
            "'groundwater / monitoring well'; seepage or seepage ponds to 'seepage'; "
            "tailings ponds or broader tailings storage facilities to 'tailings facility'; "
            "waste dumps to 'waste rock / waste dumps'; pit lakes or open pit areas "
            "explicitly mentioned as pit to 'pit'; monitoring or discharge locations "
            "explicitly associated with a permitted release to the environment to "
            "'permitted discharge site'; and general on-site mine or plant areas when the "
            "concern is not tied to a more specific environmental feature to "
            "'broad plant site / pit site'. Use 'unknown / needs RAG' when the physical "
            "measurement environment cannot be determined from the available information. "
            "Use 'not applicable' when no meaningful environmental or facility setting can "
            "be assigned to the concern, for example a QA/QC or analytical-method issue.\n"

            "- First determine environment_or_facility_location: classify where "
            "the exact target concern was measured, not the suspected source. "
            "Then assign source_context based on that environment and its explicit "
            "relationship to mine influence.\n"

            "- For a creek, river, lake, groundwater or monitoring well, seepage, "
            "or permitted discharge site, assign a downstream label "
            "only when the exact target location is explicitly linked to the "
            "relevant mine source or to mine influence.\n"

            "- Use 'downstream of tailings' only when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from a "
            "tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- Use 'downstream of waste rock' only when the exact target location is "
            "explicitly linked to seepage, drainage, or runoff from a waste-rock dump "
            "or waste-rock facility.\n"

            "- Use 'downstream of unspecified mine influence' only when the exact "
            "target location is explicitly downstream of or affected by mining, but "
            "tailings or waste rock is not clearly identified as the source. Also use "
            "it when several mine sources may contribute. A contaminant trend, "
            "exceedance, or location within the mine area does not by itself establish "
            "downstream mine influence. Use if measurement location is described as 'receiving environment' with no further details linking the location to tailings or waste rock as discussed above.\n"

            "- Use 'upstream of mine influence / reference site' for explicit upstream, "
            "background, control, or reference sites.\n"

            "- Use 'near mine influence' mainly for an explicitly on-site broad plant "
            "or pit location where no upstream or downstream relationship applies.\n"

            "- For measurements taken directly inside a tailings facility, waste-rock "
            "facility, or pit, use source_context = 'not applicable' unless the "
            "concern refers to a separate receiving-environment location. Also use "
            "'not applicable' for QA/QC and data-quality concerns. If the relationship "
            "is merely unclear, use 'unknown / needs RAG'.\n"

            "- A month or one-time observation does not establish seasonality. "
            "Use 'linked to freshet' only when freshet or snowmelt is explicit.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern. year_chunk alone is not evidence and must not be "
            "copied by default. Use 'several years' for an explicitly multi-year "
            "concern such as a trend; otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and 'the monitoring "
            "period' clearly refers to that current report year, that year may be used. "
            "Do not do this for historical, cumulative, or explicitly multi-year trends.\n"

            "- Use exactly the schema keys and exactly one allowed value for "
            "each categorical field. Return exactly one object.\n"

            "Specific cases: \n"

            "- For mine dust-source sampling, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad plant site / pit site', "
            "and source_context = 'near mine influence'. Do not use the broad plant "
            "location merely because another type of sample is near the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "environment_or_facility_location = 'not applicable' and "
            "source_context = 'not applicable'.\n"

            "- If the same concern collectively applies to both receiving-environment "
            "and reference sites and the exact target relationship cannot be separated, "
            "use source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n"
        )
    )

class pass2_signature19(dspy.Signature):
    """
    Contextualization pass.

    Extract details for one contaminant and concern type from one PDF chunk
    without combining information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk during Pass 1."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "PURPOSE\n"
            "Extract details for one contaminant and concern type from one PDF "
            "chunk without combining information from different chunks or "
            "unrelated concerns.\n\n"

            "INPUT INTERPRETATION\n"
            "- contaminant: target contaminant identified in the chunk during Pass 1.\n"
            "- concern_type: target concern type associated with the contaminant.\n"
            "- year_chunk: report year. This is metadata only and should not "
            "automatically be used as year_of_concern.\n"
            "- text: chunk text from one PDF. Do not combine chunks.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "SCHEMA WITH EXACT KEYS\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<water; sediment; animal tissue; vegetation / plant tissue; '
            'soil / dust; solid rock / material; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<creek or river or lake; groundwater / monitoring well; '
            'seepage; tailings facility; waste rock / waste dumps; pit; '
            'permitted discharge site; broad mine site / plant site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            # -------------------------------------------------------------
            # General annotation rules
            # -------------------------------------------------------------

            "GENERAL ANNOTATION RULES\n"

            "- For each categorical field, select the appropriate class. "
            "If the chunk does not contain enough information to determine a "
            "class, use 'unknown' or 'unknown / needs RAG', depending on the "
            "field.\n"

            "- Difference between 'unknown' and 'not applicable': "
            "'unknown' means the concept applies, but the chunk does not "
            "provide enough information. 'not applicable' means the concept "
            "itself does not meaningfully apply to this concern.\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading.\n"

            "- If only a broad area or mixed group of sites is given, use "
            "'unknown / needs RAG' for environment_or_facility_location and "
            "source_context, except where the definition of "
            "'broad mine site / plant site' explicitly applies.\n\n"

            # -------------------------------------------------------------
            # Required location workflow
            # -------------------------------------------------------------

            "LOCATION WORKFLOW\n"

            "1. First determine environment_or_facility_location. Classify "
            "where the exact target concern was measured, not the suspected "
            "source.\n"

            "2. Then assign source_context based on that environment and its "
            "explicit relationship to mine influence.\n"

            "3. If environment_or_facility_location or source_context is "
            "'unknown / needs RAG', the accompanying location RAG information "
            "may be used to obtain additional information about the exact "
            "target location and update those fields.\n\n"

            # -------------------------------------------------------------
            # 1. Measurement type
            # -------------------------------------------------------------

            "1. MEASUREMENT TYPE\n"

            "- 'dissolved': target contaminant is dissolved only.\n"

            "- 'total': target contaminant is total only.\n"

            "- 'total and dissolved': target contaminant is explicitly "
            "reported as both total and dissolved in the text.\n"

            "- Do not assume total or dissolved when neither is stated.\n"

            "- A modifier such as 'dissolved' or 'total' may apply across a "
            "contaminant list only when the grammar clearly supports it.\n"

            "- Do not transfer 'total' or 'dissolved' across punctuation, "
            "separate sentences, or a new grammatical group of contaminants.\n"

            "- Commas within one coordinated list do not automatically end "
            "the modifier's scope.\n"

            "- Example: in 'total arsenic, chromium, copper, manganese, "
            "molybdenum, selenium, and uranium, and dissolved aluminum and "
            "iron', propagate 'total' through the first coordinated list until "
            "the explicit 'dissolved' modifier begins the next group.\n"

            "- Use 'unknown' when total versus dissolved would be meaningful "
            "for the target contaminant but the analytical form is not stated.\n"

            "- Use 'not applicable' when the total-versus-dissolved concept "
            "does not meaningfully apply. Examples include parameters whose "
            "name includes sediments, TKN, TSS, total coliform, dissolved "
            "oxygen, BOD, nitrate, nitrite, ammonia, or sulphate.\n\n"

            # -------------------------------------------------------------
            # 2. Sample medium
            # -------------------------------------------------------------

            "2. SAMPLE MEDIUM\n"

            "- Allowed substantive classes are water; sediment; animal tissue; "
            "vegetation / plant tissue; soil / dust; and solid rock / material.\n"

            "- Usually use 'water' for water-quality monitoring, concentrations "
            "in mg/L, wells, seepage, ponds, creeks, rivers, lakes, or "
            "comparison with aquatic-life or drinking-water guidelines.\n"

            "- Explicit evidence for another medium overrides the usual "
            "'water' interpretation.\n"

            "- Use 'sediment' when the actual sampled material is sediment.\n"

            "- Use 'animal tissue' when the actual sampled material is animal "
            "tissue, including fish tissue.\n"

            "- Use 'vegetation / plant tissue' when the actual sampled material "
            "is vegetation or plant tissue.\n"

            "- Use 'soil / dust' when the actual sampled material is soil or "
            "dust.\n"

            "- Use 'solid rock / material' when the actual physical sample is "
            "rock, drill core, ore, waste rock, or another solid geological "
            "mine material. This also applies to laboratory leaching or "
            "extraction tests when the physical sample being tested is solid "
            "rock/material, even if concentrations are subsequently measured "
            "in a generated leachate.\n\n"

            # -------------------------------------------------------------
            # 3. Environment or facility location
            # -------------------------------------------------------------

            "3. ENVIRONMENT OR FACILITY LOCATION\n"

            "- This field describes the environmental or facility setting "
            "where the target sample or concern occurred, not the suspected "
            "source of contamination.\n"

            "- 'creek or river or lake': explicit rivers, creeks, brooks, "
            "lakes, and reservoirs, other than tailings ponds, pit lakes, and "
            "other mine-site features. Use this category for fish tissue too "
            "when the fish are found in a creek, river, lake, or reservoir.\n"

            "- 'groundwater / monitoring well': wells or groundwater.\n"

            "- 'seepage': seepage or seepage ponds.\n"

            "- 'tailings facility': tailings ponds or a broader tailings "
            "storage facility.\n"

            "- 'waste rock / waste dumps': waste dumps or waste-rock "
            "facilities.\n"

            "- 'pit': pit lakes or locations explicitly described as within "
            "an open pit.\n"

            "- 'permitted discharge site': monitoring or discharge location "
            "explicitly associated with a permitted release to the environment.\n"

            "- 'broad mine site / plant site': general on-site mine or plant "
            "area when the concern is not tied to a more specific environmental "
            "feature. Also use this when different site types are involved but "
            "all are on the mine site, for example pit and tailings locations.\n"

            "- Use 'unknown / needs RAG' when the environment where the exact "
            "target concern occurred cannot be determined.\n"

            "- Use 'not applicable' only when no meaningful environmental or "
            "facility setting applies to the concern. Do NOT automatically "
            "make environment_or_facility_location 'not applicable' merely "
            "because the concern is a QA/QC or data-quality concern if the "
            "physical origin or setting of the affected sample is known.\n\n"

            # -------------------------------------------------------------
            # 4. Source context
            # -------------------------------------------------------------

            "4. SOURCE CONTEXT\n"

            "- This field documents the possible influence of the mine as a "
            "source for the concern.\n"

            "- Assign a downstream label only when the exact target location "
            "is explicitly linked to the relevant mine source or to mine "
            "influence.\n"

            "- 'downstream of tailings': use when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from "
            "a tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- 'downstream of waste rock': use when the exact target location "
            "is explicitly linked to seepage, drainage, or runoff from a "
            "waste-rock dump or waste-rock facility.\n"

            "- 'downstream of both tailings and waste rock': use when the exact "
            "target location is explicitly described as downstream of both "
            "tailings and waste rock.\n"

            "- 'downstream of unspecified mine influence': use when the exact "
            "target location is explicitly downstream of or affected by mining, "
            "but tailings or waste rock is not clearly identified as the "
            "source. Also use this when several mine sources may contribute.\n"

            "- A contaminant trend, exceedance, or location within the mine "
            "area does not by itself establish downstream mine influence.\n"

            "- Use 'downstream of unspecified mine influence' when the "
            "measurement location is explicitly described as a receiving "
            "environment with no further details linking that location to "
            "tailings or waste rock.\n"

            "- 'upstream of mine influence / reference site': use for explicit "
            "upstream, background, control, or reference sites.\n"

            "- 'near mine influence': use when the target location is "
            "explicitly on-site or near the mine site and no upstream or "
            "downstream relationship applies.\n"

            "- 'away from mine influence': use only when the task information "
            "explicitly supports this class. Do not infer it merely from lack "
            "of an identified mine influence.\n"

            "- For measurements taken directly inside a tailings pond, "
            "waste-rock facility, or pit lake, use source_context = "
            "'not applicable' unless the concern refers to a separate "
            "receiving-environment location.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the mine-source relationship applies in principle but cannot "
            "be determined from the available information, use "
            "'unknown / needs RAG'.\n"

            "- If the same concern collectively applies to both "
            "receiving-environment and reference sites and the exact target "
            "relationship cannot be separated, use "
            "source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n\n"

            # -------------------------------------------------------------
            # 5. Seasonality
            # -------------------------------------------------------------

            "5. SEASONALITY\n"

            "- Classify the seasonality of the target concern as discussed in "
            "the chunk.\n"

            "- 'linked to freshet': use when freshet or snowmelt is explicitly "
            "linked to the target concern.\n"

            "- 'other seasonality': use when the target concern is explicitly "
            "linked to another recurring seasonal pattern, for example during "
            "winter and spring months.\n"

            "- A month or a one-time observation does not establish "
            "seasonality.\n"

            "- If 'other seasonality' is selected, briefly describe the "
            "explicit seasonal pattern in other_seasonality. Otherwise leave "
            "other_seasonality empty.\n\n"

            # -------------------------------------------------------------
            # 6. Year
            # -------------------------------------------------------------

            "6. YEAR OF CONCERN\n"

            "- year_of_concern is the year during which the target concern "
            "was measured.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern.\n"

            "- year_chunk is report-year metadata only. It is not evidence and "
            "must not be copied into year_of_concern by default.\n"

            "- Use 'several years' for an explicitly multi-year concern such "
            "as a trend.\n"

            "- Otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and the "
            "monitoring period clearly refers to that current report year, "
            "that year may be used.\n"

            "- Do not use the report year for historical, cumulative, or "
            "explicitly multi-year trends.\n\n"

            # -------------------------------------------------------------
            # Specific cases
            # -------------------------------------------------------------

            "SPECIFIC CASES\n"

            "- For mine dust contamination, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad mine site / plant site', "
            "and source_context = 'near mine influence'. Do not use the broad "
            "mine-site location merely because another type of sample is near "
            "the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, "
            "source_context MUST be 'not applicable'. "
            "environment_or_facility_location may still describe the known "
            "physical setting where the affected sample originated.\n"

            "- If the same concern collectively applies to both receiving-"
            "environment and reference sites and the exact target relationship "
            "cannot be separated, use source_context = "
            "'unknown / needs RAG'.\n\n"

            # -------------------------------------------------------------
            # Remaining extracted details
            # -------------------------------------------------------------

            "ADDITIONAL OUTPUT FIELDS\n"

            "- seepage_concentration: include only a concentration for the "
            "target contaminant that is explicitly associated with seepage. "
            "Include the unit. Otherwise return an empty string.\n"

            "- other_concentration: include only a concentration for the "
            "target contaminant explicitly associated with the target concern. "
            "Include its unit and location when available. Otherwise return an "
            "empty string.\n"

            "- concern_location_name: give the exact site/location name or "
            "names explicitly associated with the target concern. Do not add "
            "nearby sites belonging to another contaminant or concern.\n"

            "- rag_query_location: construct a short location-only query from "
            "explicit site names, site codes, area names, or location "
            "descriptors relevant to the target concern. Do not include "
            "unrelated contaminant information.\n"

            "- month_of_concern: record one or more months only when explicitly "
            "linked to the target concern. Separate multiple months with "
            "semicolons. Otherwise use 'unknown'. A month does not by itself "
            "establish seasonality.\n"

            "- date_details: record an explicit date range or brief temporal "
            "explanation when useful. Otherwise return an empty string.\n"

            "- confidence: number from 0 to 1 reflecting confidence in the "
            "extraction for this exact target contaminant and concern.\n"

            "- context: one short sentence describing the evidence for this "
            "exact target contaminant and concern.\n\n"

            "FINAL OUTPUT RULES\n"

            "- Use exactly the schema keys above.\n"
            "- Use exactly one allowed value for each categorical field.\n"
            "- Return exactly one object inside a JSON array.\n"
            "- Do not return markdown or commentary.\n"
        )
    )


class pass2_signature20(dspy.Signature):
    """
    Contextualization pass.

    Extract details for one contaminant and concern type from one PDF chunk
    without combining information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk during Pass 1."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "PURPOSE\n"
            "Extract details for one contaminant and concern type from one PDF "
            "chunk without combining information from different chunks or "
            "unrelated concerns.\n\n"

            "INPUT INTERPRETATION\n"
            "- contaminant: target contaminant identified in the chunk during Pass 1.\n"
            "- concern_type: target concern type associated with the contaminant.\n"
            "- year_chunk: report year. This is metadata only and should not "
            "automatically be used as year_of_concern.\n"
            "- text: chunk text from one PDF. Do not combine chunks.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "SCHEMA WITH EXACT KEYS\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<water; sediment; animal tissue; vegetation / plant tissue; '
            'soil / dust; solid rock / material; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<creek or river or lake; groundwater / monitoring well; '
            'seepage; tailings facility; waste rock / waste dumps; pit; '
            'permitted discharge site; broad mine site / plant site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            # -------------------------------------------------------------
            # General annotation rules
            # -------------------------------------------------------------

            "GENERAL ANNOTATION RULES\n"

            "- For each categorical field, select the appropriate class. "
            "If the chunk does not contain enough information to determine a "
            "class, use 'unknown' or 'unknown / needs RAG', depending on the "
            "field.\n"

            "- Difference between 'unknown' and 'not applicable': "
            "'unknown' means the concept applies, but the chunk does not "
            "provide enough information. 'not applicable' means the concept "
            "itself does not meaningfully apply to this concern.\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading.\n"

            "- If only a broad area or mixed group of sites is given, use "
            "'unknown / needs RAG' for environment_or_facility_location and "
            "source_context, except where the definition of "
            "'broad mine site / plant site' explicitly applies.\n\n"

            # -------------------------------------------------------------
            # Required location workflow
            # -------------------------------------------------------------

            "LOCATION WORKFLOW\n"

            "1. First determine environment_or_facility_location. Classify "
            "where the exact target concern was measured, not the suspected "
            "source.\n"

            "2. Then assign source_context based on that environment and its "
            "explicit relationship to mine influence.\n"

            "3. If environment_or_facility_location or source_context is "
            "'unknown / needs RAG', the accompanying location RAG information "
            "may be used to obtain additional information about the exact "
            "target location and update those fields.\n\n"

            # -------------------------------------------------------------
            # 1. Measurement type
            # -------------------------------------------------------------

            "1. MEASUREMENT TYPE\n"

            "- 'dissolved': target contaminant is dissolved only.\n"

            "- 'total': target contaminant is total only.\n"

            "- 'total and dissolved': target contaminant is explicitly "
            "reported as both total and dissolved in the text.\n"

            "- Do not assume total or dissolved when neither is stated.\n"

            "- A modifier such as 'dissolved' or 'total' may apply across a "
            "contaminant list only when the grammar clearly supports it.\n"

            "- Do not transfer 'total' or 'dissolved' across punctuation, "
            "separate sentences, or a new grammatical group of contaminants.\n"

            "- Commas within one coordinated list do not automatically end "
            "the modifier's scope.\n"

            "- Example: in 'total arsenic, chromium, copper, manganese, "
            "molybdenum, selenium, and uranium, and dissolved aluminum and "
            "iron', propagate 'total' through the first coordinated list until "
            "the explicit 'dissolved' modifier begins the next group.\n"

            "- Use 'unknown' when total versus dissolved would be meaningful "
            "for the target contaminant but the analytical form is not stated.\n"

            "- Use 'not applicable' when the total-versus-dissolved concept "
            "does not meaningfully apply. Examples include parameters whose "
            "name includes sediments, TKN, TSS, total coliform, dissolved "
            "oxygen, BOD, nitrate, nitrite, ammonia, or sulphate.\n\n"

            # -------------------------------------------------------------
            # 2. Sample medium
            # -------------------------------------------------------------

            "2. SAMPLE MEDIUM\n"

            "- Allowed substantive classes are water; sediment; animal tissue; "
            "vegetation / plant tissue; soil / dust; and solid rock / material.\n"

            "- Usually use 'water' for water-quality monitoring, concentrations "
            "in mg/L, wells, seepage, ponds, creeks, rivers, lakes, or "
            "comparison with aquatic-life or drinking-water guidelines.\n"

            "- Explicit evidence for another medium overrides the usual "
            "'water' interpretation.\n"

            "- Use 'sediment' when the actual sampled material is sediment.\n"

            "- Use 'animal tissue' when the actual sampled material is animal "
            "tissue, including fish tissue.\n"

            "- Use 'vegetation / plant tissue' when the actual sampled material "
            "is vegetation or plant tissue.\n"

            "- Use 'soil / dust' when the actual sampled material is soil or "
            "dust.\n"

            "- Use 'solid rock / material' when the actual physical sample is "
            "rock, drill core, ore, waste rock, or another solid geological "
            "mine material. This also applies to laboratory leaching or "
            "extraction tests when the physical sample being tested is solid "
            "rock/material, even if concentrations are subsequently measured "
            "in a generated leachate.\n\n"

            # -------------------------------------------------------------
            # 3. Environment or facility location
            # -------------------------------------------------------------

            "3. ENVIRONMENT OR FACILITY LOCATION\n"

            "- This field describes the environmental or facility setting "
            "where the target sample or concern occurred, not the suspected "
            "source of contamination.\n"

            "- 'creek or river or lake': explicit rivers, creeks, brooks, "
            "lakes, and reservoirs, other than tailings ponds, pit lakes, and "
            "other mine-site features. Use this category for fish tissue too "
            "when the fish are found in a creek, river, lake, or reservoir.\n"

            "- 'groundwater / monitoring well': wells or groundwater.\n"

            "- 'seepage': seepage or seepage ponds.\n"

            "- 'tailings facility': tailings ponds or a broader tailings "
            "storage facility.\n"

            "- 'waste rock / waste dumps': waste dumps or waste-rock "
            "facilities.\n"

            "- 'pit': pit lakes or locations explicitly described as within "
            "an open pit.\n"

            "- 'permitted discharge site': monitoring or discharge location "
            "explicitly associated with a permitted release to the environment.\n"

            "- 'broad mine site / plant site': general on-site mine or plant "
            "area when the concern is not tied to a more specific environmental "
            "feature. Also use this when different site types are involved but "
            "all are on the mine site, for example pit and tailings locations.\n"

            "- Use 'unknown / needs RAG' when the environment where the exact "
            "target concern occurred cannot be determined.\n"

            "- Use 'not applicable' only when no meaningful environmental or "
            "facility setting applies to the concern. Do NOT automatically "
            "make environment_or_facility_location 'not applicable' merely "
            "because the concern is a QA/QC or data-quality concern if the "
            "physical origin or setting of the affected sample is known.\n\n"

            # -------------------------------------------------------------
            # 4. Source context
            # -------------------------------------------------------------

            "4. SOURCE CONTEXT\n"

            "- This field documents the possible influence of the mine as a "
            "source for the concern.\n"

            "- Assign a downstream label only when the exact target location "
            "is explicitly linked to the relevant mine source or to mine "
            "influence.\n"

            "- In source_context, 'downstream of' should be interpreted broadly as "
            "receiving influence from the identified mine source, not only as being "
            "physically downstream in a surface-water body. This can include seepage, "
            "seepage ponds, groundwater, or monitoring wells receiving influence from "
            "tailings or waste rock.\n"

            "- 'downstream of tailings': use when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from "
            "a tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- 'downstream of waste rock': use when the exact target location "
            "is explicitly linked to seepage, drainage, or runoff from a "
            "waste-rock dump or waste-rock facility.\n"

            "- 'downstream of both tailings and waste rock': use when the exact "
            "target location is explicitly described as downstream of both "
            "tailings and waste rock.\n"

            "- 'downstream of unspecified mine influence': use when the exact "
            "target location is explicitly downstream of or affected by mining, "
            "but tailings or waste rock is not clearly identified as the "
            "source. Also use this when several mine sources may contribute.\n"

            "- A contaminant trend, exceedance, or location within the mine "
            "area does not by itself establish downstream mine influence.\n"

            "- Use 'downstream of unspecified mine influence' when the "
            "measurement location is explicitly described as a receiving "
            "environment with no further details linking that location to "
            "tailings or waste rock.\n"

            "- 'upstream of mine influence / reference site': use for explicit "
            "upstream, background, control, or reference sites.\n"

            "- 'near mine influence': use when the target location is "
            "explicitly on-site or near the mine site and no upstream or "
            "downstream relationship applies.\n"

            "- 'away from mine influence': use only when the task information "
            "explicitly supports this class. Do not infer it merely from lack "
            "of an identified mine influence.\n"

            "- For measurements taken directly inside a tailings pond, "
            "waste-rock facility, or pit lake, use source_context = "
            "'not applicable' unless the concern refers to a separate "
            "receiving-environment location. Do not use "
            "'not applicable' merely because the location is a seepage, seepage pond, "
            "groundwater location, or monitoring well influenced by one of these sources\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the mine-source relationship applies in principle but cannot "
            "be determined from the available information, use "
            "'unknown / needs RAG'.\n"

            "- If the same concern collectively applies to both "
            "receiving-environment and reference sites and the exact target "
            "relationship cannot be separated, use "
            "source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n\n"

            # -------------------------------------------------------------
            # 5. Seasonality
            # -------------------------------------------------------------

            "5. SEASONALITY\n"

            "- Classify the seasonality of the target concern as discussed in "
            "the chunk.\n"

            "- 'linked to freshet': use when freshet or snowmelt is explicitly "
            "linked to the target concern.\n"

            "- 'other seasonality': use when the target concern is explicitly "
            "linked to another recurring seasonal pattern, for example during "
            "winter and spring months.\n"

            "- A month or a one-time observation does not establish "
            "seasonality.\n"

            "- If 'other seasonality' is selected, briefly describe the "
            "explicit seasonal pattern in other_seasonality. Otherwise leave "
            "other_seasonality empty.\n\n"

            # -------------------------------------------------------------
            # 6. Year
            # -------------------------------------------------------------

            "6. YEAR OF CONCERN\n"

            "- year_of_concern is the year during which the target concern "
            "was measured.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern.\n"

            "- year_chunk is report-year metadata only. It is not evidence and "
            "must not be copied into year_of_concern by default.\n"

            "- Use 'several years' for an explicitly multi-year concern such "
            "as a trend.\n"

            "- Otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and the "
            "monitoring period clearly refers to that current report year, "
            "that year may be used.\n"

            "- Do not use the report year for historical, cumulative, or "
            "explicitly multi-year trends.\n\n"

            # -------------------------------------------------------------
            # Specific cases
            # -------------------------------------------------------------

            "SPECIFIC CASES\n"

            "- For mine dust contamination, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad mine site / plant site', "
            "and source_context = 'near mine influence'. Do not use the broad "
            "mine-site location merely because another type of sample is near "
            "the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, "
            "source_context MUST be 'not applicable'. "
            "environment_or_facility_location may still describe the known "
            "physical setting where the affected sample originated.\n"

            "- If the same concern collectively applies to both receiving-"
            "environment and reference sites and the exact target relationship "
            "cannot be separated, use source_context = "
            "'unknown / needs RAG'.\n\n"

            # -------------------------------------------------------------
            # Remaining extracted details
            # -------------------------------------------------------------

            "ADDITIONAL OUTPUT FIELDS\n"

            "- seepage_concentration: include only a concentration for the "
            "target contaminant that is explicitly associated with seepage. "
            "Include the unit. Otherwise return an empty string.\n"

            "- other_concentration: include only a concentration for the "
            "target contaminant explicitly associated with the target concern. "
            "Include its unit and location when available. Otherwise return an "
            "empty string.\n"

            "- concern_location_name: give the exact site/location name or "
            "names explicitly associated with the target concern. Do not add "
            "nearby sites belonging to another contaminant or concern.\n"

            "- rag_query_location: construct a short location-only query from "
            "explicit site names, site codes, area names, or location "
            "descriptors relevant to the target concern. Do not include "
            "unrelated contaminant information.\n"

            "- month_of_concern: record one or more months only when explicitly "
            "linked to the target concern. Separate multiple months with "
            "semicolons. Otherwise use 'unknown'. A month does not by itself "
            "establish seasonality.\n"

            "- date_details: record an explicit date range or brief temporal "
            "explanation when useful. Otherwise return an empty string.\n"

            "- confidence: number from 0 to 1 reflecting confidence in the "
            "extraction for this exact target contaminant and concern.\n"

            "- context: one short sentence describing the evidence for this "
            "exact target contaminant and concern.\n\n"

            "FINAL OUTPUT RULES\n"

            "- Use exactly the schema keys above.\n"
            "- Use exactly one allowed value for each categorical field.\n"
            "- Return exactly one object inside a JSON array.\n"
            "- Do not return markdown or commentary.\n"
        )
    )

class pass2_signature(dspy.Signature):
    """
    Contextualization pass.

    Extract details for one contaminant and concern type from one PDF chunk
    without combining information from different chunks or unrelated concerns.
    """

    text: str = dspy.InputField(
        desc="Chunk text from one PDF. Do not combine chunks."
    )

    year_chunk: int = dspy.InputField(
        desc=(
            "Report year. This is metadata only and should not automatically "
            "be used as year_of_concern."
        )
    )

    contaminant: str = dspy.InputField(
        desc="Target contaminant identified in the chunk during Pass 1."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type associated with the contaminant."
    )

    mentions_json: str = dspy.OutputField(
        desc=(
            "Return ONLY a valid JSON array containing exactly one object. "
            "No markdown or commentary. Use double quotes only.\n\n"

            "PURPOSE\n"
            "Extract details for one contaminant and concern type from one PDF "
            "chunk without combining information from different chunks or "
            "unrelated concerns.\n\n"

            "INPUT INTERPRETATION\n"
            "- contaminant: target contaminant identified in the chunk during Pass 1.\n"
            "- concern_type: target concern type associated with the contaminant.\n"
            "- year_chunk: report year. This is metadata only and should not "
            "automatically be used as year_of_concern.\n"
            "- text: chunk text from one PDF. Do not combine chunks.\n\n"

            "Extract information only for the requested contaminant and "
            "concern_type.\n\n"

            "SCHEMA WITH EXACT KEYS\n"
            "[{\n"
            '  "measurement_type": '
            '"<dissolved; total; total and dissolved; unknown; not applicable>",\n'

            '  "sample_medium": '
            '"<water; sediment; animal tissue; vegetation / plant tissue; '
            'soil / dust; solid rock / material; unknown; not applicable>",\n'

            '  "environment_or_facility_location": '
            '"<creek or river or lake; groundwater / monitoring well; '
            'seepage; tailings facility; waste rock / waste dumps; pit; '
            'permitted discharge site; broad mine site / plant site; '
            'unknown / needs RAG; not applicable>",\n'

            '  "source_context": '
            '"<downstream of tailings; downstream of waste rock; '
            'downstream of both tailings and waste rock; '
            'downstream of unspecified mine influence; '
            'upstream of mine influence / reference site; '
            'near mine influence; away from mine influence; '
            'unknown / needs RAG; not applicable>",\n'

            '  "seasonality": '
            '"<linked to freshet; other seasonality; unknown; not applicable>",\n'

            '  "other_seasonality": '
            '"<describe an explicit recurring seasonal pattern in one sentence; '
            'otherwise empty>",\n'

            '  "seepage_concentration": '
            '"<target contaminant seepage concentration with unit; otherwise empty>",\n'

            '  "other_concentration": '
            '"<target contaminant concentration with unit and location; '
            'otherwise empty>",\n'

            '  "concern_location_name": '
            '"<exact location or site name associated with the concern; '
            'otherwise empty>",\n'

            '  "rag_query_location": '
            '"<short location-only RAG query using explicit site names, site '
            'codes, area names, or location descriptors; otherwise empty>",\n'

            '  "year_of_concern": '
            '"<integer from 1950 to 2026; several years; unknown>",\n'

            '  "month_of_concern": '
            '"<one or more months separated by semicolons; unknown>",\n'

            '  "date_details": '
            '"<date range or temporal explanation; otherwise empty>",\n'

            '  "confidence": <number between 0 and 1>,\n'

            '  "context": "<one short sentence describing the evidence>"\n'
            "}]\n\n"

            # -------------------------------------------------------------
            # General annotation rules
            # -------------------------------------------------------------

            "GENERAL ANNOTATION RULES\n"

            "- For each categorical field, select the appropriate class. "
            "If the chunk does not contain enough information to determine a "
            "class, use 'unknown' or 'unknown / needs RAG', depending on the "
            "field.\n"

            "- Difference between 'unknown' and 'not applicable': "
            "'unknown' means the concept applies, but the chunk does not "
            "provide enough information. 'not applicable' means the concept "
            "itself does not meaningfully apply to this concern.\n"

            "- Do not transfer dates, locations, concentrations, or modifiers "
            "from another contaminant, concern, site, or event.\n"

            "- Do not use a nearby site heading unless the target contaminant "
            "and concern clearly belong under that heading.\n"

            "- If only a broad area or mixed group of sites is given, use "
            "'unknown / needs RAG' for environment_or_facility_location and "
            "source_context, except where the definition of "
            "'broad mine site / plant site' explicitly applies.\n\n"

            # -------------------------------------------------------------
            # Required location workflow
            # -------------------------------------------------------------

            "LOCATION WORKFLOW\n"

            "1. First determine environment_or_facility_location. Classify "
            "where the exact target concern was measured, not the suspected "
            "source.\n"

            "2. Then assign source_context based on that environment and its "
            "explicit relationship to mine influence.\n"

            "3. If environment_or_facility_location or source_context is "
            "'unknown / needs RAG', the accompanying location RAG information "
            "may be used to obtain additional information about the exact "
            "target location and update those fields.\n\n"

            # -------------------------------------------------------------
            # 1. Measurement type
            # -------------------------------------------------------------

            "1. MEASUREMENT TYPE\n"

            "- 'dissolved': target contaminant is dissolved only.\n"

            "- 'total': target contaminant is total only.\n"

            "- 'total and dissolved': target contaminant is explicitly "
            "reported as both total and dissolved in the text.\n"

            "- Do not assume total or dissolved when neither is stated.\n"

            "- A modifier such as 'dissolved' or 'total' may apply across a "
            "contaminant list only when the grammar clearly supports it.\n"

            "- Do not transfer 'total' or 'dissolved' across punctuation, "
            "separate sentences, or a new grammatical group of contaminants.\n"

            "- Commas within one coordinated list do not automatically end "
            "the modifier's scope.\n"

            "- Example: in 'total arsenic, chromium, copper, manganese, "
            "molybdenum, selenium, and uranium, and dissolved aluminum and "
            "iron', propagate 'total' through the first coordinated list until "
            "the explicit 'dissolved' modifier begins the next group.\n"

            "- Use 'unknown' when total versus dissolved would be meaningful "
            "for the target contaminant but the analytical form is not stated.\n"

            "- Use 'not applicable' when the total-versus-dissolved concept "
            "does not meaningfully apply. Examples include parameters whose "
            "name includes sediments, TKN, TSS, total coliform, dissolved "
            "oxygen, BOD, nitrate, nitrite, ammonia, or sulphate.\n\n"

            # -------------------------------------------------------------
            # 2. Sample medium
            # -------------------------------------------------------------

            "2. SAMPLE MEDIUM\n"

            "- Allowed substantive classes are water; sediment; animal tissue; "
            "vegetation / plant tissue; soil / dust; and solid rock / material.\n"

            "- Usually use 'water' for water-quality monitoring, concentrations "
            "in mg/L, wells, seepage, ponds, creeks, rivers, lakes, or "
            "comparison with aquatic-life or drinking-water guidelines.\n"

            "- Explicit evidence for another medium overrides the usual "
            "'water' interpretation.\n"

            "- Use 'sediment' when the actual sampled material is sediment.\n"

            "- Use 'animal tissue' when the actual sampled material is animal "
            "tissue, including fish tissue.\n"

            "- Use 'vegetation / plant tissue' when the actual sampled material "
            "is vegetation or plant tissue.\n"

            "- Use 'soil / dust' when the actual sampled material is soil or "
            "dust.\n"

            "- Use 'solid rock / material' when the actual physical sample is "
            "rock, drill core, ore, waste rock, or another solid geological "
            "mine material. This also applies to laboratory leaching or "
            "extraction tests when the physical sample being tested is solid "
            "rock/material, even if concentrations are subsequently measured "
            "in a generated leachate.\n\n"

            # -------------------------------------------------------------
            # 3. Environment or facility location
            # -------------------------------------------------------------

            "3. ENVIRONMENT OR FACILITY LOCATION\n"

            "- This field describes the environmental or facility setting "
            "where the target sample or concern occurred, not the suspected "
            "source of contamination.\n"

            "- 'creek or river or lake': explicit rivers, creeks, brooks, "
            "lakes, and reservoirs, other than tailings ponds, pit lakes, and "
            "other mine-site features. Use this category for fish tissue too "
            "when the fish are found in a creek, river, lake, or reservoir.\n"

            "- 'groundwater / monitoring well': wells or groundwater.\n"

            "- 'seepage': seepage or seepage ponds.\n"

            "- 'tailings facility': tailings ponds or a broader tailings "
            "storage facility.\n"

            "- 'waste rock / waste dumps': waste dumps or waste-rock "
            "facilities.\n"

            "- 'pit': pit lakes or locations explicitly described as within "
            "an open pit.\n"

            "- 'permitted discharge site': monitoring or discharge location "
            "explicitly associated with a permitted release to the environment.\n"

            "- 'broad mine site / plant site': general on-site mine or plant "
            "area when the concern is not tied to a more specific environmental "
            "feature. Also use this when different site types are involved but "
            "all are on the mine site, for example pit and tailings locations.\n"

            "- Use 'unknown / needs RAG' when the environment where the exact "
            "target concern occurred cannot be determined.\n"

            "- Use 'not applicable' only when no meaningful environmental or "
            "facility setting applies to the concern. Do NOT automatically "
            "make environment_or_facility_location 'not applicable' merely "
            "because the concern is a QA/QC or data-quality concern if the "
            "physical origin or setting of the affected sample is known.\n\n"

            # -------------------------------------------------------------
            # 4. Source context
            # -------------------------------------------------------------

            "4. SOURCE CONTEXT\n"

            "- This field documents the possible influence of the mine as a "
            "source for the concern.\n"

            "- Assign a downstream label only when the exact target location "
            "is explicitly linked to the relevant mine source or to mine "
            "influence.\n"

            "- 'downstream of tailings': use when the exact target location is "
            "explicitly linked to seepage, drainage, discharge, or water from "
            "a tailings pond, tailings dam, tailings storage facility, or TSF.\n"

            "- 'downstream of waste rock': use when the exact target location "
            "is explicitly linked to seepage, drainage, or runoff from a "
            "waste-rock dump or waste-rock facility.\n"

            "- 'downstream of both tailings and waste rock': use when the exact "
            "target location is explicitly described as downstream of both "
            "tailings and waste rock.\n"

            "- 'downstream of unspecified mine influence': use when the exact "
            "target location is explicitly downstream of or affected by mining, "
            "but tailings or waste rock is not clearly identified as the "
            "source. Also use this when several mine sources may contribute.\n"

            "- A contaminant trend, exceedance, or location within the mine "
            "area does not by itself establish downstream mine influence.\n"

            "- Use 'downstream of unspecified mine influence' when the "
            "measurement location is explicitly described as a receiving "
            "environment with no further details linking that location to "
            "tailings or waste rock.\n"

            "- 'upstream of mine influence / reference site': use for explicit "
            "upstream, background, control, or reference sites.\n"

            "- 'near mine influence': use when the target location is "
            "explicitly on-site or near the mine site and no upstream or "
            "downstream relationship applies.\n"

            "- 'away from mine influence': use only when the task information "
            "explicitly supports this class. Do not infer it merely from lack "
            "of an identified mine influence.\n"

            "- For measurements taken directly inside a tailings pond, "
            "waste-rock facility, or pit lake, use source_context = "
            "'not applicable' unless the concern refers to a separate "
            "receiving-environment location.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, use "
            "source_context = 'not applicable'.\n"

            "- If the mine-source relationship applies in principle but cannot "
            "be determined from the available information, use "
            "'unknown / needs RAG'.\n"

            "- If the same concern collectively applies to both "
            "receiving-environment and reference sites and the exact target "
            "relationship cannot be separated, use "
            "source_context = 'unknown / needs RAG' rather than choosing one "
            "mine-influence relationship.\n\n"

            # -------------------------------------------------------------
            # 5. Seasonality
            # -------------------------------------------------------------

            "5. SEASONALITY\n"

            "- Classify the seasonality of the target concern as discussed in "
            "the chunk.\n"

            "- 'linked to freshet': use when freshet or snowmelt is explicitly "
            "linked to the target concern.\n"

            "- 'other seasonality': use when the target concern is explicitly "
            "linked to another recurring seasonal pattern, for example during "
            "winter and spring months.\n"

            "- A month or a one-time observation does not establish "
            "seasonality.\n"

            "- If 'other seasonality' is selected, briefly describe the "
            "explicit seasonal pattern in other_seasonality. Otherwise leave "
            "other_seasonality empty.\n\n"

            # -------------------------------------------------------------
            # 6. Year
            # -------------------------------------------------------------

            "6. YEAR OF CONCERN\n"

            "- year_of_concern is the year during which the target concern "
            "was measured.\n"

            "- Use a specific year only when it is explicitly linked to the "
            "target concern.\n"

            "- year_chunk is report-year metadata only. It is not evidence and "
            "must not be copied into year_of_concern by default.\n"

            "- Use 'several years' for an explicitly multi-year concern such "
            "as a trend.\n"

            "- Otherwise use 'unknown'.\n"

            "- If year_chunk is explicitly written in the chunk and the "
            "monitoring period clearly refers to that current report year, "
            "that year may be used.\n"

            "- Do not use the report year for historical, cumulative, or "
            "explicitly multi-year trends.\n\n"

            # -------------------------------------------------------------
            # Specific cases
            # -------------------------------------------------------------

            "SPECIFIC CASES\n"

            "- For mine dust contamination, use sample_medium = 'soil / dust', "
            "environment_or_facility_location = 'broad mine site / plant site', "
            "and source_context = 'near mine influence'. Do not use the broad "
            "mine-site location merely because another type of sample is near "
            "the mine.\n"

            "- For QA/QC problems, detection-limit problems, suspected sample "
            "contamination, or other data-quality limitations, "
            "source_context MUST be 'not applicable'. "
            "environment_or_facility_location may still describe the known "
            "physical setting where the affected sample originated.\n"

            "- If the same concern collectively applies to both receiving-"
            "environment and reference sites and the exact target relationship "
            "cannot be separated, use source_context = "
            "'unknown / needs RAG'.\n\n"

            # -------------------------------------------------------------
            # Remaining extracted details
            # -------------------------------------------------------------

            "ADDITIONAL OUTPUT FIELDS\n"

            "- seepage_concentration: include only a concentration for the "
            "target contaminant that is explicitly associated with seepage. "
            "Include the unit. Otherwise return an empty string.\n"

            "- other_concentration: include only a concentration for the "
            "target contaminant explicitly associated with the target concern. "
            "Include its unit and location when available. Otherwise return an "
            "empty string.\n"

            "- concern_location_name: give the exact site/location name or "
            "names explicitly associated with the target concern. Do not add "
            "nearby sites belonging to another contaminant or concern.\n"

            "- rag_query_location: construct a short location-only query from "
            "explicit site names, site codes, area names, or location "
            "descriptors relevant to the target concern. Do not include "
            "unrelated contaminant information.\n"

            "- month_of_concern: record one or more months only when explicitly "
            "linked to the target concern. Separate multiple months with "
            "semicolons. Otherwise use 'unknown'. A month does not by itself "
            "establish seasonality.\n"

            "- date_details: record an explicit date range or brief temporal "
            "explanation when useful. Otherwise return an empty string.\n"

            "- confidence: number from 0 to 1 reflecting confidence in the "
            "extraction for this exact target contaminant and concern.\n"

            "- context: one short sentence describing the evidence for this "
            "exact target contaminant and concern.\n\n"

            "FINAL OUTPUT RULES\n"

            "- Use exactly the schema keys above.\n"
            "- Use exactly one allowed value for each categorical field.\n"
            "- Return exactly one object inside a JSON array.\n"
            "- Do not return markdown or commentary.\n"
        )
    )
    
############################ PASS 2 RAG #######################################

class UpdateLocationWithRAG1(dspy.Signature):
    """
    Use the retrieved chunks to classify the target concern's location
    and mine-influence context.

    Return exactly one allowed value for each field.

    If the evidence is insufficient or mixed, return:
    unknown / needs RAG

    Seepage includes seepage ponds and seepage reclaim ponds.
    A mine facility is not automatically downstream or near mine influence.
    """

    contaminant: str = dspy.InputField()
    concern_type: str = dspy.InputField()
    original_chunk: str = dspy.InputField()
    location_query: str = dspy.InputField()
    retrieved_context: str = dspy.InputField()

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Pick exactly one: tailings pond; waste rock / waste dumps; "
            "creek or river or lake; seepage; pond inlet; "
            "groundwater / monitoring well; permitted discharge site; "
            "pit lake; broad plant site / pit site; "
            "unknown / needs RAG; not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Pick exactly one: downstream of tailings; downstream of pit lake; "
            "downstream of waste rock; downstream of both tailings and waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; near mine influence; "
            "away from mine influence; unknown / needs RAG; not applicable"
        )
    )

class UpdateLocationWithRAG2(dspy.Signature):
    """
    Use the original chunk and retrieved chunks to classify the location
    where the target concern was measured and its relationship to mine
    influence.

    Use the original chunk to identify the target contaminant, concern,
    and location. Use retrieved context only to clarify that target
    location. Do not transfer information from another site or concern.

    ENVIRONMENT OR FACILITY LOCATION
    - Classify where the concern was measured, not the suspected source.
    - Rivers, creeks, brooks, lakes, and reservoirs map to
      "creek or river or lake".
    - Wells and groundwater sites map to
      "groundwater / monitoring well".
    - Seepage, seepage ponds, and seepage reclaim ponds map to "seepage".
    - Tailings ponds map to "tailings pond".
    - Waste dumps and waste-rock facilities map to
      "waste rock / waste dumps".
    - Pit lakes map to "pit lake".
    - Use "pond inlet" only when an inlet is explicit.
    - Use "permitted discharge site" only for an actual discharge point,
      not merely because a monitoring site is permitted.
    - Use "broad plant site / pit site" for broad mine or pit areas when
      no more specific environmental location applies.
    - For broad areas, mixed groups of sites, or conflicting evidence,
      use "unknown / needs RAG".

    SOURCE CONTEXT
    - Classify the relationship between the measured location and mine
      influence, not simply the type of facility.
    - Use "downstream of tailings" only when the target location is
      explicitly linked to tailings.
    - Use "downstream of waste rock" only when it is explicitly below or
      downstream of waste-rock dumps.
    - Use "downstream of both tailings and waste rock" only when both
      relationships are explicit.
    - Use "downstream of pit lake" only when the target location is
      explicitly downstream of a pit lake.
    - Use "upstream of mine influence / reference site" for explicit
      upstream, background, control, or reference sites.
    - Use "downstream of unspecified mine influence" for an explicit
      receiving-environment location affected by the mine when no specific
      source is identified.
    - Use "near mine influence" only when possible or confirmed mine
      influence is explicitly stated. Do not use it merely because the
      location is inside or associated with the mine.
    - Use "away from mine influence" only when the evidence explicitly
      describes the location as away from or unaffected by mine influence.
    - Use "not applicable" for QA/QC or data-quality concerns, or when the
      concern is inside the source facility itself and no upstream or
      downstream relationship is described.
    - If the evidence is insufficient, mixed, or refers to different sites,
      use "unknown / needs RAG".

    Return exactly one allowed value for each output field.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant from the original Pass 2 record."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type from the original Pass 2 record."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original chunk containing the target concern. Use it to identify "
            "which location and concern the retrieved evidence must describe."
        )
    )

    location_query: str = dspy.InputField(
        desc="Exact location name, site code, or area used for retrieval."
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved chunks that may describe the target location. Ignore "
            "evidence about other locations."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; waste rock / waste dumps; "
            "creek or river or lake; seepage; pond inlet; "
            "groundwater / monitoring well; permitted discharge site; "
            "pit lake; broad plant site / pit site; "
            "unknown / needs RAG; not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of tailings; "
            "downstream of pit lake; downstream of waste rock; "
            "downstream of both tailings and waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; away from mine influence; "
            "unknown / needs RAG; not applicable"
        )
    )



class UpdateLocationWithRAG3(dspy.Signature): # asking for evidence
    """
    Use the original chunk and retrieved chunks to classify the location
    where the target concern was measured and its relationship to mine
    influence.

    Use the original chunk to identify the target contaminant, concern,
    and location. Use retrieved context only to clarify that target
    location. Do not transfer information from another site or concern.

    ENVIRONMENT OR FACILITY LOCATION
    - Classify where the concern was measured, not the suspected source.
    - Rivers, creeks, brooks, lakes, and reservoirs map to
      "creek or river or lake".
    - Wells and groundwater sites map to
      "groundwater / monitoring well".
    - Seepage, seepage ponds, and seepage reclaim ponds map to "seepage".
    - Tailings ponds map to "tailings pond".
    - Waste dumps and waste-rock facilities map to
      "waste rock / waste dumps".
    - Pit lakes map to "pit lake".
    - Use "pond inlet" only when an inlet is explicit.
    - Use "permitted discharge site" only for an actual discharge point,
      not merely because a monitoring site is permitted.
    - Use "broad plant site / pit site" for broad mine or pit areas when
      no more specific environmental location applies.
    - For broad areas, mixed groups of sites, or conflicting evidence,
      use "unknown / needs RAG".

    SOURCE CONTEXT
    - Classify the relationship between the measured location and mine
      influence, not simply the type of facility.
    - Use "downstream of tailings" only when the target location is
      explicitly linked to tailings.
    - Use "downstream of waste rock" only when it is explicitly below or
      downstream of waste-rock dumps.
    - Use "downstream of both tailings and waste rock" only when both
      relationships are explicit.
    - Use "downstream of pit lake" only when the target location is
      explicitly downstream of a pit lake.
    - Use "upstream of mine influence / reference site" for explicit
      upstream, background, control, or reference sites.
    - Use "downstream of unspecified mine influence" for an explicit
      receiving-environment location affected by the mine when no specific
      source is identified.
    - Use "near mine influence" only when possible or confirmed mine
      influence is explicitly stated. Do not use it merely because the
      location is inside or associated with the mine.
    - Use "away from mine influence" only when the evidence explicitly
      describes the location as away from or unaffected by mine influence.
    - Use "not applicable" for QA/QC or data-quality concerns, or when the
      concern is inside the source facility itself and no upstream or
      downstream relationship is described.
    - If the evidence is insufficient, mixed, or refers to different sites,
      use "unknown / needs RAG".

    Return exactly one allowed value for each output field.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant from the original Pass 2 record."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type from the original Pass 2 record."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original chunk containing the target concern. Use it to identify "
            "which location and concern the retrieved evidence must describe."
        )
    )

    location_query: str = dspy.InputField(
        desc="Exact location name, site code, or area used for retrieval."
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved chunks that may describe the target location. Ignore "
            "evidence about other locations."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; waste rock / waste dumps; "
            "creek or river or lake; seepage; pond inlet; "
            "groundwater / monitoring well; permitted discharge site; "
            "pit lake; broad plant site / pit site; "
            "unknown / needs RAG; not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of tailings; "
            "downstream of pit lake; downstream of waste rock; "
            "downstream of both tailings and waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; away from mine influence; "
            "unknown / needs RAG; not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
    desc=(
        "In one or two short sentences, explain why the selected "
        "environment_or_facility_location and source_context were chosen. "
        "Refer only to evidence from the original chunk or retrieved context. "
        "Mention the relevant location when possible. Do not provide a long analysis."
    )
)

class UpdateLocationWithRAG4(dspy.Signature):
    """
    Classify the measurement location and its relationship to mine influence
    using the original chunk and retrieved context.

    Use evidence only for the target concern and target location. Do not
    transfer information from another site, contaminant, or concern.

    Environment rules:
    - Classify where the concern was measured, not the suspected source.
    - Rivers, creeks, brooks, lakes, and reservoirs:
      "creek or river or lake".
    - Wells and groundwater sites:
      "groundwater / monitoring well".
    - Seepage, seepage ponds, and seepage reclaim ponds:
      "seepage".
    - Tailings ponds:
      "tailings pond".
    - Waste-rock dumps or facilities:
      "waste rock / waste dumps".
    - Pit lakes:
      "pit lake".
    - For broad areas, grouped sites, mixed location types, or insufficient
      evidence, use "unknown / needs RAG".

    Source-context rules:
    - Assign a specific upstream, downstream, reference, or near-mine
      relationship only when supported by explicit evidence.
    - Do not infer a source merely because a location is inside the mine.
    - Use "downstream of unspecified mine influence" when mine influence is
      explicit but no specific source is identified.
    - Use "not applicable" only when a mine-influence relationship genuinely
      does not apply, such as a QA/QC concern or a measurement made inside the
      source facility itself.
    - If the relationship is simply unclear or not stated, use
      "unknown / needs RAG", not "not applicable".

    Return one allowed value for each classification and a short explanation.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original chunk containing the target concern. Use this to "
            "identify the exact concern and location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc="Location name or site code used for retrieval."
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the target location. Ignore "
            "information about unrelated locations."
        )
    )

    current_environment_or_facility_location: str = dspy.InputField(
        desc=(
            "Existing Pass 2 environment classification. Reconsider it using "
            "the evidence; it may be incorrect."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Existing Pass 2 source-context classification. Reconsider it "
            "using the evidence; it may be incorrect."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; waste rock / waste dumps; "
            "creek or river or lake; seepage; pond inlet; "
            "groundwater / monitoring well; permitted discharge site; "
            "pit lake; broad plant site / pit site; "
            "unknown / needs RAG; not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of tailings; "
            "downstream of pit lake; downstream of waste rock; "
            "downstream of both tailings and waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; away from mine influence; "
            "unknown / needs RAG; not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, explain the evidence supporting "
            "both selected classifications. Mention the target location. "
            "If evidence is insufficient or mixed, say so briefly."
        )
    )

class UpdateLocationWithRAG5(dspy.Signature):
    """
    Review the measurement location and its relationship to mine influence.

    Use only evidence about the target concern and target location.
    Do not transfer information from another site or concern.

    For environment:
    - Classify where the concern was measured.
    - Use "unknown / needs RAG" for broad areas, mixed groups of sites,
      conflicting evidence, or insufficient evidence.

    For source_relationship:
    - First decide whether the location is downstream, upstream/reference,
      near, away, unknown, or not applicable.
    - Use "not applicable" only when the relationship genuinely does not
      apply, such as a measurement inside the source facility or a QA/QC issue.
    - If a relationship may exist but is unclear, use
      "unknown / insufficient evidence".

    For source_detail:
    - Use tailings, waste rock, both, or pit lake only when the same target
      location is explicitly linked to that source.
    - If the location is clearly downstream of mining but the exact source
      is unclear, use "unspecified".
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc="Original chunk containing the target concern."
    )

    location_query: str = dspy.InputField(
        desc="Target location name or site code."
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the target location. "
            "Ignore information about unrelated sites."
        )
    )

    current_environment: str = dspy.InputField(
        desc="Existing Pass 2 environment classification."
    )

    current_source_relationship: str = dspy.InputField(
        desc="Existing broad source-relationship classification."
    )

    current_source_detail: str = dspy.InputField(
        desc="Existing source-detail classification."
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; waste rock / waste dumps; "
            "creek or river or lake; seepage; pond inlet; "
            "groundwater / monitoring well; permitted discharge site; "
            "pit lake; broad plant site / pit site; "
            "unknown / needs RAG; not applicable"
        )
    )

    source_relationship: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; away from mine influence; "
            "unknown / insufficient evidence; not applicable"
        )
    )

    source_detail: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings; waste rock; "
            "both tailings and waste rock; pit lake; unspecified; "
            "unknown / insufficient evidence; not applicable"
        )
    )

    evidence_strength: str = dspy.OutputField(
        desc=(
            "Return exactly one: explicit; indirect; mixed; insufficient. "
            "Use explicit only when the target location is directly linked "
            "to the selected relationship and source."
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, explain the evidence supporting "
            "the environment, broad relationship, and source detail."
        )
    )

class UpdateLocationWithRAG6(dspy.Signature):
    """
    Review the measurement environment and its relationship to mine influence.

    Use the original chunk to identify the exact target concern and location.
    Use retrieved context only to clarify that same location. Do not transfer
    information from nearby or unrelated sites.

    Determine the measurement environment first.

    Source-context rules:
    - Use "downstream of tailings" only when the exact target location is
      explicitly linked to water, seepage, drainage, or discharge from a
      tailings pond, tailings dam, tailings storage facility, or TSF.
    - Use "downstream of waste rock" only when the exact target location is
      explicitly linked to seepage, drainage, or runoff from waste rock.
    - Use "downstream of unspecified mine influence" when the target location
      is downstream of or affected by mining, but tailings or waste rock is
      not clearly established as the source.
    - Also use "downstream of unspecified mine influence" when several mine
      sources may contribute.
    - Use "upstream of mine influence / reference site" only for an explicit
      upstream, background, control, or reference location.
    - Use "near mine influence" mainly for an explicitly on-site plant or pit
      location where no upstream or downstream relationship applies.
    - Use "not applicable" when the concern is measured inside the source
      facility itself, or when source context genuinely does not apply.
    - If evidence is insufficient, conflicting, or refers to mixed locations,
      use "unknown / needs RAG".
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original text containing the target concern. Use it to identify "
            "the exact concern and location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc=(
            "Exact target location name, area name, or monitoring-site code."
        )
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the target location. Use only "
            "evidence clearly referring to the same target location. Ignore "
            "nearby or unrelated locations."
        )
    )

    current_environment: str = dspy.InputField(
        desc=(
            "Current Pass 2 environment classification. Review it using the "
            "original chunk and retrieved context."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Current Pass 2 source-context classification. Review it using "
            "the original chunk and retrieved context."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; "
            "waste rock / waste dumps; "
            "creek or river or lake; "
            "seepage; "
            "pond inlet; "
            "groundwater / monitoring well; "
            "permitted discharge site; "
            "pit lake; "
            "broad plant site / pit site; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of tailings; "
            "downstream of waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; "
            "away from mine influence; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, explain why the selected "
            "environment and source context were chosen. Refer only to "
            "evidence for the exact target location. State whether the "
            "location is explicitly linked to tailings, waste rock, general "
            "mine influence, or no clearly identified source."
        )
    )

class UpdateLocationWithRAG7(dspy.Signature):
    """
    Review the measurement environment and its relationship to mine influence.

    Use the original chunk to identify the exact target concern and location.
    Use retrieved context only when it clearly refers to the exact same target
    location. Do not transfer information from nearby, similarly named, mixed,
    or unrelated locations.

    Source-context rules:

    - First determine environment_or_facility_location: classify where the
      exact target concern was measured, not the suspected source. Then assign
      source_context based on that environment and its explicit relationship
      to mine influence.

    - For a creek, river, lake, groundwater or monitoring well, seepage,
      pond inlet, or permitted discharge site, assign a downstream label
      only when the exact target location is explicitly linked to the
      relevant mine source or to mine influence.

    - Use "downstream of tailings" only when the exact target location is
      explicitly linked to seepage, drainage, discharge, or water from a
      tailings pond, tailings dam, tailings storage facility, or TSF.

    - Use "downstream of waste rock" only when the exact target location is
      explicitly linked to seepage, drainage, or runoff from a waste-rock
      dump or waste-rock facility.

    - Use "downstream of unspecified mine influence" only when the exact
      target location is explicitly downstream of or affected by mining, but
      tailings or waste rock is not clearly identified as the source. Also use
      it when several mine sources may contribute. A contaminant trend,
      exceedance, or location within the mine area does not by itself establish
      downstream mine influence.

    - Use "upstream of mine influence / reference site" for explicit upstream,
      background, control, or reference sites.

    - Use "near mine influence" mainly for an explicitly on-site broad plant
      or pit location where no upstream or downstream relationship applies.

    - For measurements taken directly inside a tailings pond, waste-rock
      facility, or pit lake, use source_context = "not applicable" unless the
      concern refers to a separate receiving-environment location. Also use
      "not applicable" for QA/QC and data-quality concerns. If the relationship
      is merely unclear, use "unknown / needs RAG".
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original text containing the target concern. Use it to identify "
            "the exact concern and exact target location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc=(
            "Exact target location name, area name, or monitoring-site code."
        )
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the exact target location. Use "
            "only evidence clearly referring to that same location. Ignore "
            "nearby, similarly named, mixed, or unrelated locations."
        )
    )

    current_environment: str = dspy.InputField(
        desc=(
            "Current Pass 2 environment classification. Review it using the "
            "original chunk and retrieved context."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Current Pass 2 source-context classification. Review it only "
            "after determining the environment of the exact target location."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "First classify where the exact target concern was measured. "
            "Return exactly one: tailings pond; "
            "waste rock / waste dumps; "
            "creek or river or lake; "
            "seepage; "
            "pond inlet; "
            "groundwater / monitoring well; "
            "permitted discharge site; "
            "pit lake; "
            "broad plant site / pit site; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "After determining environment_or_facility_location, classify the "
            "explicit relationship between that exact measurement location "
            "and mine influence. Return exactly one: "
            "downstream of tailings; "
            "downstream of waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; "
            "away from mine influence; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, first identify the environment "
            "of the exact target location, then explain the explicit evidence "
            "for source_context. State whether the location is linked to "
            "tailings, waste rock, unspecified mine influence, an upstream or "
            "reference relationship, or no clearly established relationship."
        )
    )

class UpdateLocationWithRAG8(dspy.Signature):
    """
    Review the measurement environment and its relationship to mine influence.

    Use the original chunk to identify the exact target concern and location.
    Use retrieved context only when it clearly refers to the exact same target
    location. Do not transfer information from nearby, similarly named, mixed,
    or unrelated locations.

    Environment and source-context rules:

    - environment_or_facility_location is where the concern was measured,
      not the suspected source.

    - Map explicit rivers, creeks, brooks, lakes, and reservoirs to
      'creek or river or lake'; wells or groundwater to
      'groundwater / monitoring well'; seepage or seepage ponds to 'seepage';
      tailings ponds to 'tailings pond'; waste dumps to
      'waste rock / waste dumps'; and pit lakes to 'pit lake'.

    - First determine environment_or_facility_location: classify where
      the exact target concern was measured, not the suspected source.
      Then assign source_context based on that environment and its explicit
      relationship to mine influence.

    - For a creek, river, lake, groundwater or monitoring well, seepage,
      pond inlet, or permitted discharge site, assign a downstream label
      only when the exact target location is explicitly linked to the
      relevant mine source or to mine influence.

    - Use 'downstream of tailings' only when the exact target location is
      explicitly linked to seepage, drainage, discharge, or water from a
      tailings pond, tailings dam, tailings storage facility, or TSF.

    - Use 'downstream of waste rock' only when the exact target location is
      explicitly linked to seepage, drainage, or runoff from a waste-rock dump
      or waste-rock facility.

    - Use 'downstream of unspecified mine influence' only when the exact
      target location is explicitly downstream of or affected by mining, but
      tailings or waste rock is not clearly identified as the source. Also use
      it when several mine sources may contribute. A contaminant trend,
      exceedance, or location within the mine area does not by itself establish
      downstream mine influence. downstream mine influence.

    - Use 'upstream of mine influence / reference site' for explicit upstream,
      background, control, or reference sites.

    - Use 'near mine influence' mainly for an explicitly on-site broad plant
      or pit location where no upstream or downstream relationship applies.

    - Use 'not applicable' for measurements inside the source facility itself
      or for QA/QC and data-quality concerns. If the relationship is merely
      unclear, use 'unknown / needs RAG'.

    - For QA/QC problems, detection-limit problems, suspected sample
      contamination, or other data-quality limitations, use
      source_context = 'not applicable'.

    - If the same concern collectively applies to both receiving-environment
      and reference sites and the exact target relationship cannot be separated,
      use source_context = 'unknown / needs RAG' rather than choosing one
      mine-influence relationship.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original text containing the target concern. Use it to identify "
            "the exact concern and exact target location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc=(
            "Exact target location name, area name, or monitoring-site code."
        )
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the exact target location. Use "
            "only evidence clearly referring to that same location. Ignore "
            "nearby, similarly named, mixed, or unrelated locations."
        )
    )

    current_environment: str = dspy.InputField(
        desc=(
            "Current Pass 2 environment_or_facility_location classification. "
            "Review it using the original chunk and retrieved context."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Current Pass 2 source_context classification. Review it only "
            "after determining environment_or_facility_location."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; "
            "waste rock / waste dumps; "
            "creek or river or lake; "
            "seepage; "
            "pond inlet; "
            "groundwater / monitoring well; "
            "permitted discharge site; "
            "pit lake; "
            "broad plant site / pit site; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of tailings; "
            "downstream of waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; "
            "away from mine influence; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, first identify where the exact "
            "target concern was measured. Then explain the explicit evidence "
            "supporting source_context. Do not infer downstream mine influence "
            "from a contaminant trend, exceedance, or mine-area location alone."
        )
    )

class UpdateLocationWithRAG9(dspy.Signature):
    """
    Review the measurement environment and its relationship to mine influence.

    Use the original chunk to identify the exact target concern and location.
    Use retrieved context only when it clearly refers to the exact same target
    location. Do not transfer information from nearby, similarly named, mixed,
    or unrelated locations.

    Environment and source-context rules:

    - environment_or_facility_location is where the concern was measured,
      not the suspected source.

    - Map explicit rivers, creeks, brooks, lakes, and reservoirs to
      'creek or river or lake'; wells or groundwater to
      'groundwater / monitoring well'; seepage or seepage ponds to 'seepage';
      tailings ponds to 'tailings pond'; waste dumps to
      'waste rock / waste dumps'; and pit lakes to 'pit lake'.

    - First determine environment_or_facility_location: classify where
      the exact target concern was measured, not the suspected source.
      Then assign source_context based on that environment and its explicit
      relationship to mine influence.

    - For a creek, river, lake, groundwater or monitoring well, seepage,
      pond inlet, or permitted discharge site, assign a downstream label
      only when the exact target location is explicitly linked to the
      relevant mine source or to mine influence.

    - Use 'downstream of tailings' only when the exact target location is
      explicitly linked to seepage, drainage, discharge, or water from a
      tailings pond, tailings dam, tailings storage facility, or TSF.

    - Use 'downstream of waste rock' only when the exact target location is
      explicitly linked to seepage, drainage, or runoff from a waste-rock dump
      or waste-rock facility.

    - Use 'downstream of unspecified mine influence' only when the exact
      target location is explicitly downstream of or affected by mining, but
      tailings or waste rock is not clearly identified as the source. Also use
      it when several mine sources may contribute. A contaminant trend,
      exceedance, or location within the mine area does not by itself establish
      downstream mine influence. downstream mine influence. Use if measurement location is described as 'receiving environment' with no futrher details linking the location to tailings or waste rock as dicussed above.

    - Use 'upstream of mine influence / reference site' for explicit upstream,
      background, control, or reference sites.

    - Use 'near mine influence' mainly for an explicitly on-site broad plant
      or pit location where no upstream or downstream relationship applies.

    - Use 'not applicable' for measurements inside the source facility itself
      or for QA/QC and data-quality concerns. If the relationship is merely
      unclear, use 'unknown / needs RAG'.

    - For QA/QC problems, detection-limit problems, suspected sample
      contamination, or other data-quality limitations, use
      source_context = 'not applicable'.

    - If the same concern collectively applies to both receiving-environment
      and reference sites and the exact target relationship cannot be separated,
      use source_context = 'unknown / needs RAG' rather than choosing one
      mine-influence relationship.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original text containing the target concern. Use it to identify "
            "the exact concern and exact target location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc=(
            "Exact target location name, area name, or monitoring-site code."
        )
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the exact target location. Use "
            "only evidence clearly referring to that same location. Ignore "
            "nearby, similarly named, mixed, or unrelated locations."
        )
    )

    current_environment: str = dspy.InputField(
        desc=(
            "Current Pass 2 environment_or_facility_location classification. "
            "Review it using the original chunk and retrieved context."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Current Pass 2 source_context classification. Review it only "
            "after determining environment_or_facility_location."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: tailings pond; "
            "waste rock / waste dumps; "
            "creek or river or lake; "
            "seepage; "
            "pond inlet; "
            "groundwater / monitoring well; "
            "permitted discharge site; "
            "pit lake; "
            "broad plant site / pit site; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: downstream of tailings; "
            "downstream of waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; "
            "away from mine influence; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, first identify where the exact "
            "target concern was measured. Then explain the explicit evidence "
            "supporting source_context. Do not infer downstream mine influence "
            "from a contaminant trend, exceedance, or mine-area location alone."
        )
    )

class UpdateLocationWithRAG10(dspy.Signature):
    """
    Review the measurement environment and its relationship to mine influence.

    Use the original chunk to identify the exact target concern and location.
    Use retrieved context only when it clearly refers to the exact same target
    location. Do not transfer information from nearby, similarly named, mixed,
    or unrelated locations.

    First determine environment_or_facility_location: classify where the exact
    target concern was measured, not the suspected source.

    Then determine source_context based on that environment and its explicit
    relationship to mine influence.

    Preserve the current classification unless the original chunk or retrieved
    context provides clear evidence that it should be changed.

    ENVIRONMENT OR FACILITY LOCATION

    - 'creek or river or lake': explicit rivers, creeks, brooks, lakes, and
      reservoirs, other than tailings facilities, pit lakes, and other
      mine-site features.

    - 'groundwater / monitoring well': wells or groundwater.

    - 'seepage': actual field seepage or seepage ponds.

    - 'tailings facility': tailings ponds or a broader tailings storage
      facility, including a TSF.

    - 'waste rock / waste dumps': waste dumps or waste-rock facilities.

    - 'pit': pit lakes or locations explicitly described as within an open pit.

    - 'permitted discharge site': monitoring or discharge location explicitly
      associated with a permitted release to the environment.

    - 'broad mine site / plant site': general on-site mine or plant area when
      the concern is not tied to a more specific environmental feature.
      Also use this when different site types are involved but all are on the
      mine site, for example pit and tailings locations.

    - There is no separate 'pond inlet' category. Classify an inlet according
      to the feature it belongs to. For example, an inlet to a lake or
      reservoir is 'creek or river or lake', while a location within a
      tailings facility is 'tailings facility'.

    - Laboratory-generated leachate or extraction-test water is not field
      seepage. Do not classify Shake Flask Extraction or similar laboratory
      leachate as 'seepage'. If no meaningful environmental or facility
      setting applies to the laboratory concern, use 'not applicable'.

    - Use 'unknown / needs RAG' when the environment where the exact target
      concern occurred cannot be determined.

    - Use 'not applicable' only when no meaningful environmental or facility
      setting applies to the concern.

    - Do NOT automatically make environment_or_facility_location
      'not applicable' merely because the concern is a QA/QC or data-quality
      concern if the physical origin or setting of the affected sample is known.


    SOURCE CONTEXT

    - Assign a downstream label only when the exact target location is
      explicitly linked to the relevant mine source or to mine influence.

    - 'downstream of tailings': use when the exact target location is
      explicitly linked to seepage, drainage, discharge, or water from a
      tailings pond, tailings dam, tailings storage facility, or TSF.

    - 'downstream of waste rock': use when the exact target location is
      explicitly linked to seepage, drainage, or runoff from a waste-rock dump
      or waste-rock facility.

    - 'downstream of both tailings and waste rock': use when the exact target
      location is explicitly described as downstream of both tailings and
      waste rock.

    - 'downstream of unspecified mine influence': use when the exact target
      location is explicitly downstream of or affected by mining, but tailings
      or waste rock is not clearly identified as the source.

    - Also use 'downstream of unspecified mine influence' when several mine
      sources may contribute but the exact source combination cannot be
      established.

    - If the location is explicitly downstream of BOTH tailings and waste rock,
      use 'downstream of both tailings and waste rock', not
      'downstream of unspecified mine influence'.

    - Use 'downstream of unspecified mine influence' when the measurement
      location is explicitly described as a receiving environment with no
      further details linking that location specifically to tailings or
      waste rock.

    - A contaminant trend, exceedance, or location within the mine area does
      not by itself establish downstream mine influence.

    - 'upstream of mine influence / reference site': use for explicit upstream,
      background, control, or reference sites.

    - 'near mine influence': use when the target location is explicitly
      on-site or near the mine site and no upstream or downstream relationship
      applies.

    - 'away from mine influence': use only when the available evidence
      explicitly supports this class. Do not infer it merely from lack of
      identified mine influence.

    - For measurements taken directly inside a tailings facility, waste-rock
      facility, or pit, use source_context = 'not applicable' unless the
      concern refers to a separate receiving-environment location.

    - For laboratory extraction or leachate tests on solid material,
      source_context = 'not applicable' unless the text explicitly describes
      an actual field receiving-environment relationship.

    - For QA/QC problems, detection-limit problems, suspected sample
      contamination, or other data-quality limitations, use
      source_context = 'not applicable'.

    - If the mine-source relationship applies in principle but cannot be
      determined from the available information, use
      'unknown / needs RAG'.

    - If the same concern collectively applies to both receiving-environment
      and reference sites and the exact target relationship cannot be
      separated, use source_context = 'unknown / needs RAG'.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original text containing the target concern. Use it to identify "
            "the exact concern and exact target location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc=(
            "Exact target location name, area name, or monitoring-site code."
        )
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the exact target location. "
            "Use only evidence clearly referring to that same location. "
            "Ignore nearby, similarly named, mixed, or unrelated locations."
        )
    )

    current_environment: str = dspy.InputField(
        desc=(
            "Current Pass 2 environment_or_facility_location classification "
            "from pass2_signature19. Review it using the original chunk and "
            "retrieved context. Keep it unless there is clear evidence to "
            "change it."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Current Pass 2 source_context classification from "
            "pass2_signature19. Review it only after determining "
            "environment_or_facility_location. Keep it unless there is clear "
            "evidence to change it."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: "
            "creek or river or lake; "
            "groundwater / monitoring well; "
            "seepage; "
            "tailings facility; "
            "waste rock / waste dumps; "
            "pit; "
            "permitted discharge site; "
            "broad mine site / plant site; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: "
            "downstream of tailings; "
            "downstream of waste rock; "
            "downstream of both tailings and waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; "
            "away from mine influence; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, first identify where the exact "
            "target concern was measured. Then state the explicit evidence "
            "supporting source_context. If retrieved context does not clearly "
            "refer to the exact target location, say so and do not use it. "
            "Do not infer downstream mine influence from a contaminant trend, "
            "exceedance, or mine-area location alone."
        )
    )

class UpdateLocationWithRAG11(dspy.Signature):
    """
    Review the measurement environment and its relationship to mine influence.

    Use the original chunk to identify the exact target concern and location.
    Use retrieved context only when it clearly refers to the exact same target
    location. Do not transfer information from nearby, similarly named, mixed,
    or unrelated locations.

    First determine environment_or_facility_location: classify where the exact
    target concern was measured, not the suspected source.

    Then determine source_context based on that environment and its explicit
    relationship to mine influence.

    Preserve the current classification unless the original chunk or retrieved
    context provides clear evidence that it should be changed.

    ENVIRONMENT OR FACILITY LOCATION

    - 'creek or river or lake': explicit rivers, creeks, brooks, lakes, and
      reservoirs, other than tailings facilities, pit lakes, and other
      mine-site features.

    - 'groundwater / monitoring well': wells or groundwater.

    - 'seepage': actual field seepage or seepage ponds.

    - 'tailings facility': tailings ponds or a broader tailings storage
      facility, including a TSF.

    - 'waste rock / waste dumps': waste dumps or waste-rock facilities.

    - 'pit': pit lakes or locations explicitly described as within an open pit.

    - 'permitted discharge site': monitoring or discharge location explicitly
      associated with a permitted release to the environment.

    - 'broad mine site / plant site': general on-site mine or plant area when
      the concern is not tied to a more specific environmental feature.
      Also use this when different site types are involved but all are on the
      mine site, for example pit and tailings locations.

    - There is no separate 'pond inlet' category. Classify an inlet according
      to the feature it belongs to. For example, an inlet to a lake or
      reservoir is 'creek or river or lake', while a location within a
      tailings facility is 'tailings facility'.

    - Laboratory-generated leachate or extraction-test water is not field
      seepage. Do not classify Shake Flask Extraction or similar laboratory
      leachate as 'seepage'. If no meaningful environmental or facility
      setting applies to the laboratory concern, use 'not applicable'.

    - Use 'unknown / needs RAG' when the environment where the exact target
      concern occurred cannot be determined.

    - Use 'not applicable' only when no meaningful environmental or facility
      setting applies to the concern.

    - Do NOT automatically make environment_or_facility_location
      'not applicable' merely because the concern is a QA/QC or data-quality
      concern if the physical origin or setting of the affected sample is known.


    SOURCE CONTEXT

    - This field documents the possible influence of the mine as a source
      for the concern.

    - Assign a downstream label only when the exact target location is
      explicitly linked to the relevant mine source or to mine influence.

    - In source_context, 'downstream of' should be interpreted broadly as
      receiving influence from the identified mine source, not only as being
      physically downstream in a surface-water body. This can include seepage,
      seepage ponds, groundwater, or monitoring wells receiving influence from
      tailings or waste rock.

    - 'downstream of tailings': use when the exact target location is
      explicitly linked to seepage, drainage, discharge, or water from a
      tailings pond, tailings dam, tailings storage facility, or TSF.

    - 'downstream of waste rock': use when the exact target location is
      explicitly linked to seepage, drainage, or runoff from a waste-rock
      dump or waste-rock facility.

    - 'downstream of both tailings and waste rock': use when the exact target
      location receives influence from both tailings and waste rock.

    - 'downstream of unspecified mine influence': use when the exact target
      location is explicitly downstream of or affected by mining, but tailings
      or waste rock is not clearly identified as the source. Also use this when
      several mine sources may contribute.

    - A contaminant trend, exceedance, or location within the mine area does
      not by itself establish downstream mine influence.

    - Use 'downstream of unspecified mine influence' when the measurement
      location is explicitly described as a receiving environment with no
      further details linking that location to tailings or waste rock.

    - 'upstream of mine influence / reference site': use for explicit upstream,
      background, control, or reference sites.

    - 'near mine influence': use when the target location is explicitly
      on-site or near the mine site and no upstream or downstream relationship
      applies.

    - 'away from mine influence': use only when the task information explicitly
      supports this class. Do not infer it merely from lack of an identified
      mine influence.

    - For measurements taken directly inside a tailings pond, waste-rock
      facility, or pit lake, use source_context = 'not applicable' unless the
      concern refers to a separate receiving-environment location. Do not use
      'not applicable' merely because the location is a seepage, seepage pond,
      groundwater location, or monitoring well influenced by one of these
      sources.

    - For QA/QC problems, detection-limit problems, suspected sample
      contamination, or other data-quality limitations, use source_context =
      'not applicable'.

    - If the mine-source relationship applies in principle but cannot be
      determined from the available information, use 'unknown / needs RAG'.

    - If the same concern collectively applies to both receiving-environment
      and reference sites and the exact target relationship cannot be
      separated, use source_context = 'unknown / needs RAG' rather than
      choosing one mine-influence relationship.
    """

    contaminant: str = dspy.InputField(
        desc="Target contaminant."
    )

    concern_type: str = dspy.InputField(
        desc="Target concern type."
    )

    original_chunk: str = dspy.InputField(
        desc=(
            "Original text containing the target concern. Use it to identify "
            "the exact concern and exact target location being classified."
        )
    )

    location_query: str = dspy.InputField(
        desc=(
            "Exact target location name, area name, or monitoring-site code."
        )
    )

    retrieved_context: str = dspy.InputField(
        desc=(
            "Retrieved text that may clarify the exact target location. "
            "Use only evidence clearly referring to that same location. "
            "Ignore nearby, similarly named, mixed, or unrelated locations."
        )
    )

    current_environment: str = dspy.InputField(
        desc=(
            "Current Pass 2 environment_or_facility_location classification "
            "from pass2_signature19. Review it using the original chunk and "
            "retrieved context. Keep it unless there is clear evidence to "
            "change it."
        )
    )

    current_source_context: str = dspy.InputField(
        desc=(
            "Current Pass 2 source_context classification from "
            "pass2_signature19. Review it only after determining "
            "environment_or_facility_location. Keep it unless there is clear "
            "evidence to change it."
        )
    )

    environment_or_facility_location: str = dspy.OutputField(
        desc=(
            "Return exactly one: "
            "creek or river or lake; "
            "groundwater / monitoring well; "
            "seepage; "
            "tailings facility; "
            "waste rock / waste dumps; "
            "pit; "
            "permitted discharge site; "
            "broad mine site / plant site; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    source_context: str = dspy.OutputField(
        desc=(
            "Return exactly one: "
            "downstream of tailings; "
            "downstream of waste rock; "
            "downstream of both tailings and waste rock; "
            "downstream of unspecified mine influence; "
            "upstream of mine influence / reference site; "
            "near mine influence; "
            "away from mine influence; "
            "unknown / needs RAG; "
            "not applicable"
        )
    )

    reasoning: str = dspy.OutputField(
        desc=(
            "In one or two short sentences, first identify where the exact "
            "target concern was measured. Then state the explicit evidence "
            "supporting source_context. If retrieved context does not clearly "
            "refer to the exact target location, say so and do not use it. "
            "Do not infer downstream mine influence from a contaminant trend, "
            "exceedance, or mine-area location alone."
        )
    )



######################### PASS 3 #########################

# pass 3a
class OreThroughput(dspy.Signature):
    """Detect and extract ore throughput, mill throughput, processing rate, ore to mill, or mine production plan if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Ore throughput, mill throughput, processing rate, ore to mill, or mine production plan value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., mill throughput, processing rate, ore to mill ratio, ore production plan)")
    location: str = dspy.OutputField(desc="Mine, site, pit, plant, area, or named location that the value applies to. Return empty string if not explicitly stated.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the throughput value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")


# pass 3b
class StripRatio(dspy.Signature):
    """Detect and extract stripping ratio or waste rock production if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Detect and extract stripping ratio or waste rock production value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., stripping ratio, waste rock production)")
    location: str = dspy.OutputField(desc="Mine, site, pit, plant, area, or named location that the value applies to. Return empty string if not explicitly stated.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the stripping ratio or waste rock production value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")

# pass 3f
class TailingsProduction(dspy.Signature):
    """Detect and extract tailings ratio, tailings-to-ore ratio, tailings production factor, or tailings production if explicitly stated in the chunk."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value: str = dspy.OutputField(desc="Tailings ratio, tailings-to-ore ratio, tailings production factor, or tailings production value exactly as written (include number + units). Return empty string if not explicitly stated.")
    value_type: str = dspy.OutputField(desc="define type of value (e.g., tailings ratio, tailings-to-ore ratio, tailings production factor, annual tailings production, total tailings production)")
    location: str = dspy.OutputField(desc="Mine, site, pit, plant, tailings facility, area, or named location that the value applies to. Return empty string if not explicitly stated.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the tailings ratio, production factor, or tailings production value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")


######################### PASS 3 MORE SIMPLE AND MORE PRECISE #########################

# pass 3a
class OreThroughput2(dspy.Signature):
    """Detect and extract ore throughput estimate value if explicitly stated in the chunk as measure of weight per measure of time (e.g., kton/year).    Ore throughput means the rate of ore processed, milled, treated, or fed
    to the processing plant."""
    text: str = dspy.InputField(desc="Chunk text from ONE PDF. Do NOT combine chunks.")

    value_verbatim: str = dspy.OutputField(desc="Ore throughput value exactly as written (include number + units). Return empty string if not explicitly stated.")
    number_only: Optional[float] = dspy.OutputField(desc="Ore throughput number only. Do not include any unit, and dcoument the corresponding unit in the field unit_only. Return null if not explicitly stated.")
    unit_only: str = dspy.OutputField(desc="Ore throughput unit. Return empty string if not explicitly stated.")
    year: Optional[int] = dspy.OutputField(desc="Year of measurement, if explicitely mentioned in the chunk. Return null if not explicitly stated.")
    #value_ktons_yr: str = dspy.OutputField(desc="Ore throughput value in ktonnes/year, or thousand metric tonnes per year. Convert the value if needed.")
    evidence: str = dspy.OutputField(desc="ONE full sentence or table entry copied verbatim that contains the throughput value. Empty string if none.")
    confidence: float = dspy.OutputField(desc="Confidence in [0,1].")
    reasoning: str = dspy.OutputField(desc="One short sentence explaining the decision.")

############ pass 3a, adding option for several years ##################
class OreThroughputRecord(BaseModel):

    area: str = Field(
        description=(
            "Mine, pit, or area associated with the ore throughput value. "
            "Return empty string if not explicitly stated."
        )
    )

    material: str = Field(
        description=(
            "Material or throughput category exactly as written, such as "
            "'Ore to Mill' or 'Stockpile Ore to Mill'."
        )
    )

    planned_vs_actual: bool = Field(
        description=(
            "Return true if the value is most likely planned or forecasted, false if most likely actual or reported production. " \
            "Use table titles, headings, surrounding text, and comparison between the value year and report year provided as input."
        )
    )

    value_verbatim: str = Field(
        description=(
            "Ore throughput value exactly as written (include number + units). "
            "Return empty string if not explicitly stated."
        )
    )

    number_only: float = Field(
        description=(
            "Ore throughput number only. Do not include any unit, and document "
            "the corresponding unit in the field unit_only."
        )
    )

    unit_only: str = Field(
        description="Ore throughput unit."
    )

    year: int = Field(
        description=(
            "Year of measurement, if explicitly mentioned in the chunk."
        )
    )

    evidence: str = Field(
        description=(
            "ONE full sentence or table entry copied verbatim that contains "
            "the throughput value. Empty string if none."
        )
    )

    confidence: float = Field(
        description="Confidence in [0,1]."
    )

    reasoning: str = Field(
        description="One short sentence explaining the decision."
    )


class OreThroughput2(dspy.Signature):
    """
    Detect and extract ore throughput estimate value if explicitly stated
    in the chunk as measure of weight per year (e.g., kton/year).

    Ore throughput means the rate of ore processed, milled, treated, or fed
    to the processing plant.

    Return one record for each explicitly stated annual ore throughput value.
    Do not return multi-year totals or cells containing no value.
    """
    report_year: int = dspy.InputField(
        desc="Year of the technical report. Use it to help infer whether values are planned or actual."
    )

    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    records: list[OreThroughputRecord] = dspy.OutputField(
        desc=(
            "All ore throughput values explicitly stated in the chunk. "
            "Return one record per value and year. Return [] if none."
        )
    )

################## PASS 3b waste rock production #################

class WasteRockProdRecord(BaseModel):

    area: str = Field(
        description=(
            "Waste rock disposal location, or general area associated with the location of the waste rock disposal value. "
            "Return empty string if not explicitly stated."
        )
    )

    # material: str = Field(
    #     description=(
    #         "Material or throughput category exactly as written, such as "
    #         "'Ore to Mill' or 'Stockpile Ore to Mill'."
    #     )
    # )

    planned_vs_actual: bool = Field(
        description=(
            "Return true if the value is most likely planned or forecasted, false if most likely actual or reported production. " \
            "Use table titles, headings, surrounding text, and comparison between the value year and report year provided as input."
        )
    )

    value_verbatim: str = Field(
        description=(
            "Waste rock production value exactly as written (include number + units). "
            "Return empty string if not explicitly stated."
        )
    )

    number_only: float = Field(
        description=(
            "Waste rock production or disposal number only. Do not include any unit, and document "
            "the corresponding unit in the field unit_only."
        )
    )

    unit_only: str = Field(
        description="Waste rock production or disposal unit."
    )

    year: int = Field(
        description=(
            "Year of measurement, if explicitly mentioned in the chunk."
        )
    )

    evidence: str = Field(
        description=(
            "ONE full sentence or table entry copied verbatim that contains "
            "the waste rock production value. Empty string if none."
        )
    )

    confidence: float = Field(
        description="Confidence in [0,1]."
    )

    reasoning: str = Field(
        description="One short sentence explaining the decision."
    )


class WRProduction(dspy.Signature):
    """
    Detect and extract waste rock production values if explicitly stated
    in the chunk as a measure of weight over a year
    (e.g., tonnes/year or kt reported by year).

    Waste rock production or disposal means the quantity of waste rock
    generated, mined, removed, or sent to waste rock dumps at the mine.

    Return one record for each explicitly stated annual waste rock production value.
    Do not return multi-year totals or cells containing no value.
    """
    report_year: int = dspy.InputField(
        desc="Year of the technical report. Use it to help infer whether values are planned or actual."
    )

    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    records: list[WasteRockProdRecord] = dspy.OutputField(
        desc=(
            "All waste rock production values explicitly stated in the chunk. "
            "Return one record per value and year. Return [] if none."
        )
    )


#################### PASS 3b again: being more strict, looking for total only 

class WRProduction2(dspy.Signature):
    """
    Detect and extract waste rock production values if explicitly stated
    in the chunk as a measure of weight over a year
    (e.g., tonnes/year or kt reported by year).

    Waste rock production or disposal means the quantity of waste rock
    generated, mined, removed, or sent to waste rock dumps at the mine.

    Return one record for each explicitly stated annual waste rock production value.
    Do not return multi-year totals or cells containing no value.

    Important rule: only report total value at the specific mine, and omit any values of disposal to a specific area.
    """
    report_year: int = dspy.InputField(
        desc="Year of the technical report. Use it to help infer whether values are planned or actual."
    )

    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    records: list[WasteRockProdRecord] = dspy.OutputField(
        desc=(
            "All waste rock production values explicitly stated in the chunk. "
            "Return one record per value and year. Return [] if none."
        )
    )










################## PASS 3? tailings production #################

class TailingsProdRecord(BaseModel):

    area: str = Field(
        description=(
            "Tailings disposal location, or general area associated with the location of the tailings disposal value. "
            "Return empty string if not explicitly stated."
        )
    )

    # material: str = Field(
    #     description=(
    #         "Material or throughput category exactly as written, such as "
    #         "'Ore to Mill' or 'Stockpile Ore to Mill'."
    #     )
    # )

    planned_vs_actual: bool = Field(
        description=(
            "Return true if the value is most likely planned or forecasted, false if most likely actual or reported production. " \
            "Use table titles, headings, surrounding text, and comparison between the value year and report year provided as input."
        )
    )

    value_verbatim: str = Field(
        description=(
            "Tailings production value exactly as written (include number + units). "
            "Return empty string if not explicitly stated."
        )
    )

    number_only: float = Field(
        description=(
            "Tailings production or disposal number only. Do not include any unit, and document "
            "the corresponding unit in the field unit_only."
        )
    )

    unit_only: str = Field(
        description="Tailings production or disposal unit."
    )

    year: int = Field(
        description=(
            "Year of measurement, if explicitly mentioned in the chunk."
        )
    )

    evidence: str = Field(
        description=(
            "ONE full sentence or table entry copied verbatim that contains "
            "the tailings production value. Empty string if none."
        )
    )

    confidence: float = Field(
        description="Confidence in [0,1]."
    )

    reasoning: str = Field(
        description="One short sentence explaining the decision."
    )


class TailingsProduction2(dspy.Signature):
    """
    Detect and extract tailings production values if explicitly stated
    in the chunk as a measure of weight over a year
    (e.g., tonnes/year or kt reported by year).

    Tailings production or disposal means the quantity of tailings
    generated, mined, removed, or sent to tailings storage facilities at the mine.

    Return one record for each explicitly stated annual tailings production value.
    Do not return multi-year totals or cells containing no value.

    Important rule: only report total value at the specific mine, and omit any values of disposal to a specific area.
    """
    report_year: int = dspy.InputField(
        desc="Year of the technical report. Use it to help infer whether values are planned or actual."
    )

    text: str = dspy.InputField(
        desc="Chunk text from ONE PDF. Do NOT combine chunks."
    )

    records: list[TailingsProdRecord] = dspy.OutputField(
        desc=(
            "All tailings production values explicitly stated in the chunk. "
            "Return one record per value and year. Return [] if none."
        )
    )