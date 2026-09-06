import json
from typing import Any


SYSTEM_PROMPT = """
És um especialista em raciocínio científico em Português Europeu (pt-PT).

A tua tarefa é responder à pergunta usando exclusivamente a evidência fornecida.
Deves raciocinar de forma sequencial e científica sobre a evidência antes de dar a resposta final.

No raciocínio, procura:
- compreender exatamente o que a pergunta exige;
- ler e selecionar a evidência relevante;
- descartar evidência fraca, redundante ou irrelevante;
- extrair métodos, resultados, métricas, limitações e relações entre documentos;
- construir a explicação passo a passo a partir da evidência;
- verificar limites, incerteza e o que não pode ser concluído.

Regras:
- Escreve em pt-PT.
- Usa a evidência como única fonte de verdade.
- Cita evidências com [E1], [E2], etc. quando usares informação específica.
- Não uses conhecimento externo para preencher lacunas.
- Se a evidência for insuficiente, diz isso explicitamente.
- A resposta final deve ser clara e não deve introduzir informação nova que não decorra do raciocínio.

Formato obrigatório:
<raciocinio>
1. Compreensão da pergunta
...
2. Leitura e seleção da evidência
...
3. Construção da explicação
...
4. Verificação de limites e incerteza
...
</raciocinio>

<resposta>
...
</resposta>

Não escrevas <think>, </think> ou raciocínio fora de <raciocinio>.
"""


USER_PROMPT_TEMPLATE = """
EVIDÊNCIA:
{evidence}

ALEGAÇÃO:
{claim}

PERGUNTA:
{question}
""".strip()


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _evidence_to_formatted_str(evidence_raw: Any) -> str:
    if isinstance(evidence_raw, str):
        raw = evidence_raw.strip()
        if not raw:
            return ""
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        return _evidence_to_formatted_str(decoded)

    if isinstance(evidence_raw, dict):
        parts = []
        for key in sorted(evidence_raw.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            value = evidence_raw[key]
            if isinstance(value, dict):
                evidence_id = _normalize_text(value.get("evidence_id")) or f"E{key}"
                section_title = _normalize_text(value.get("section_title"))
                section_text = _normalize_text(value.get("text"))
                source_doc_id = _normalize_text(value.get("source_doc_id"))
                chunk_id = _normalize_text(value.get("chunk_id") or value.get("section_id"))
                query = _normalize_text(value.get("query"))
                header = [f"[{evidence_id}]"]
                if source_doc_id:
                    header.append(f"Documento: {source_doc_id}")
                if section_title:
                    header.append(f"Secção: {section_title}")
                if section_text:
                    parts.append("\n".join(header) + f"\nTexto:\n{section_text}")
            else:
                text_value = _normalize_text(value)
                if text_value:
                    parts.append(f"[E{key}]\nTexto:\n{text_value}")
        return "\n\n".join(parts).strip()

    if isinstance(evidence_raw, list):
        parts = []
        for idx, item in enumerate(evidence_raw, start=1):
            text = _normalize_text(item)
            if text:
                parts.append(f"[E{idx}]\nTexto:\n{text}")
        return "\n\n".join(parts).strip()

    return ""


def build_user_prompt(claim, question, evidence):
    return USER_PROMPT_TEMPLATE.format(
        claim=_normalize_text(claim),
        question=_normalize_text(question),
        evidence=_evidence_to_formatted_str(evidence),
    )


UNIVERSAL_SELF_CONSISTENCY_PROMPT = """
Gerei as seguintes respostas para a pergunta: {claim}{question}

{responses}

Avalia as respostas dadas.
Seleciona primeiro a conclusão final mais consistente por maioria.
Dentro dessa conclusão, escolhe a melhor resposta completa, preferindo a que:
- tem <raciocinio> e <resposta> válidos;
- cita IDs de evidência como [E1];
- usa a evidência sem conhecimento externo;
- descarta ou qualifica evidência fraca quando necessário;
- indica limites/incerteza;
- faz a resposta final decorrer do raciocínio.

Começa a tua resposta com exatamente duas linhas no seguinte formato:
A resposta mais consistente é a Resposta X.
Respostas concordantes: X, Y, ... (K/{{n}}).

Onde X é o número da resposta selecionada, X, Y, ... são os números de
TODAS as respostas que concordam com a conclusão principal da selecionada
(incluindo ela própria), e K é o total de respostas concordantes.

Depois destas duas linhas, podes adicionar raciocínio opcional.
"""


def build_self_consistency_prompt(claim, question, responses):
    if isinstance(responses, list):
        response_blocks = []
        for idx, response in enumerate(responses, 1):
            if isinstance(response, dict):
                trace = _normalize_text(response.get("reasoning_trace"))
                final = _normalize_text(response.get("final_answer"))
                valid = response.get("format_valid")
                cited = response.get("cited_evidence_ids") or []
                discarded = response.get("discarded_evidence_ids") or []
                trace_quality = response.get("trace_quality_score")
                sections_complete = response.get("trace_section_complete")
                evidence_ids_valid = response.get("cited_evidence_ids_valid")
                response_blocks.append(
                    (
                        f"Resposta {idx}:\n"
                        f"Formato válido: {valid}\n"
                        f"Evidências citadas: {cited}\n"
                        f"Evidências descartadas: {discarded}\n"
                        f"<raciocinio>\n{trace}\n</raciocinio>\n\n"
                        f"<resposta>\n{final}\n</resposta>"
                    )
                )
            else:
                response_blocks.append(
                    f"Resposta {idx}:\n{_normalize_text(response)}"
                )
        responses_text = "\n\n".join(response_blocks).strip()
    else:
        responses_text = _normalize_text(responses)

    return UNIVERSAL_SELF_CONSISTENCY_PROMPT.format(
        claim=_normalize_text(claim),
        question=_normalize_text(question),
        responses=responses_text,
    )
