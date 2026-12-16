import os
import json
import time
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import APIError

MAX_TURNS = 6
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"

PRESET_CHARGES = {
    "치킨 무 국물을 식사 전 원샷한 죄": (
        "피고인은 치킨이 도착하기도 전에 치킨 무 뚜껑을 열어 국물을 단숨에 들이켠 혐의(식탁 생태계 파괴 및 동석자 경악 유발죄)로 기소되었다."
    ),
    "엘리베이터 닫힘 버튼을 0.1초 만에 누른 죄": (
        "피고인은 탑승 직후 문이 열리자마자 0.1초 만에 닫힘 버튼을 연타하여, 3미터 뒤에서 걸어오던 이웃의 승차권을 박탈한 혐의로 기소되었다."
    ),
    "탕수육 소스를 물어보지도 않고 부어버린 죄": (
        "피고인은 4인 회식 자리에서 일행의 동의 없이 탕수육 위에 소스를 전량 투하하여 찍먹파의 기본권을 침해한 혐의로 기소되었다."
    ),
    "카톡 '응' 한 글자만 보내고 3시간 잠수탄 죄": (
        "피고인은 상대방의 장문 고민 상담에 단 한 글자 '응'만 남긴 채 3시간 동안 읽씹·잠수하여 심각한 심리적 불안을 야기한 혐의로 기소되었다."
    ),
    "헬스장 원판 안 빼고 도망간 죄": (
        "피고인은 스쿼트 랙 바벨 양쪽에 20kg 원판 4장을 꽂아둔 채 물통만 챙겨 유유히 퇴장한 혐의(중량 유기죄)로 기소되었다."
    ),
    "직접 죄목 입력하기 (발표 현장 즉석 기소)": "",
}

class CourtVerdictState(BaseModel):
    turn: int = Field(description="현재 공방 라운드 (1부터 시작, 변론 입력 후 1 증가)")
    guilty_score: int = Field(description="판사의 현재 유죄 심증 퍼센트 (0~100)")
    contradiction_found: bool = Field(description="이번 변론이 이전 라운드 법정 속기록(채팅 로그)과 정면 충돌하거나 사실관계를 뒤집었는지 여부")
    quoted_transcript: str = Field(
        description="실제 모순이 적발되었을 때만 인용할 피고인의 과거 발언 원문 (예: '[1라운드 진술] \"...\"'), 없으면 '특이사항 없음'"
    )
    prosecutor_speech: str = Field(description="검사의 반박 (실제 모순이 있을 때만 과거 속기록 인용, 평소에는 이번 변론과 공소 사실 중심 반박)")
    judge_remark: str = Field(description="판사의 반응, 소송 지휘 멘트, 또는 최종 판결문")
    juror_logic: str = Field(description="이과생 배심원(논리·인과관계 중시)의 한 줄 반응")
    juror_empathy: str = Field(description="감성파 배심원(억울함·공감 중시)의 한 줄 반응")
    juror_realist: str = Field(description="현실주의 배심원(일상 경험·실용성 중시)의 한 줄 반응")
    verdict_status: str = Field(description="ONGOING, NOT_GUILTY, GUILTY 중 하나")

SYSTEM_PROMPT = f"""
당신은 코미디 역전 재판 게임 〈AI 법정 공방: 말도 안 되는 죄목 변호하기〉의 판사·검사·배심원단 시뮬레이터입니다.
플레이어는 황당한 죄목으로 기소된 피고인(또는 변호인)이며, 최대 {MAX_TURNS}라운드 안에 주관식 변론으로 무죄를 받아내야 합니다.

[모순(contradiction_found) 판정 엄격 기준]
1. 피고인이 아직 첫 변론을 하기 전(개정 선언 단계)이거나, 이전 라운드와 직접 충돌하는 발언이 없다면 반드시 contradiction_found = false 로 두세요.
2. contradiction_found = true 는 **이전 [법정 속기록]에 실제로 적힌 발언과 정면으로 충돌하거나 사실관계를 뒤집었을 때만** 사용하세요. 사소한 표현 차이, 부연 설명, 새로운 핑계/논리 추가는 모순이 아닙니다(contradiction_found = false).
3. quoted_transcript 에는 **실제 [법정 속기록]에 존재하는 문장만** 정확히 인용하세요. 속기록에 없는 말을 지어내거나 "복사붙여넣기 했다" 같은 엉뚱한 메타 드립은 절대 하지 마세요.
4. 모순이 없을 때는 검사가 피고인의 **이번 변론 논리와 공소 사실**을 정면으로 반박하고, 모순이 있을 때만 과거 속기록을 짚어 반박하세요.

[공통 규칙]
- 객관식 선택지(1, 2, 3번)는 절대 제시하지 마세요. 오직 주관식 변론만 유도합니다.
- 배심원 3인(이과생/감성파/현실주의자)은 각자의 성향에 맞게 피고인의 변론을 짧고 재치 있게 평가하세요.
- 종료 판정:
  - guilty_score <= 15 에 도달하거나, 마지막 라운드(turn > {MAX_TURNS}) 종료 시 guilty_score < 50 이면 verdict_status = "NOT_GUILTY"
  - guilty_score >= 95 에 도달하거나, 마지막 라운드(turn > {MAX_TURNS}) 종료 시 guilty_score >= 50 이면 verdict_status = "GUILTY"
  - 그 외에는 verdict_status = "ONGOING"
"""

def get_gemini_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return ""

def call_court_with_retry(api_key: str, prompt_text: str, preferred_model: str, max_retries: int = 2) -> tuple[dict, str]:
    client = genai.Client(api_key=api_key)
    models_to_try = [preferred_model]
    if FALLBACK_MODEL not in models_to_try:
        models_to_try.append(FALLBACK_MODEL)

    last_error = None
    for model_name in models_to_try:
        for attempt in range(max_retries + 1):
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=CourtVerdictState,
                        temperature=0.8,
                    ),
                )
                if not res.text:
                    raise ValueError("빈 응답을 받았습니다.")
                return json.loads(res.text), model_name
            except APIError as e:
                last_error = e
                code = getattr(e, "code", None)
                if code in (503, 429, 500) and attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_error = e
                break

    raise RuntimeError(f"모델 호출 실패: {last_error}")

st.set_page_config(page_title="AI 법정 공방 - 속기록 역공 에디션", page_icon="⚖️", layout="wide")
st.title("⚖️ AI 법정 공방: 말도 안 되는 죄목 변호하기")
st.caption("당신이 채팅창에 남긴 모든 말은 '법정 속기록'에 박제되어, 검사의 역공 증거로 쓰입니다.")

api_key = get_gemini_api_key()
with st.sidebar:
    st.header("🏛️ 법정 설정")
    if not api_key:
        input_key = st.text_input("Gemini API Key", value="", type="password")
        if input_key:
            api_key = input_key.strip()

    selected_model = st.selectbox("기본 모델 (503 시 자동 대체)", [PRIMARY_MODEL, FALLBACK_MODEL])
    selected_preset = st.selectbox("기소 죄목 선택", list(PRESET_CHARGES.keys()))
    if selected_preset == "직접 죄목 입력하기 (발표 현장 즉석 기소)":
        charge_title = st.text_input("죄목 입력", placeholder="예: 새벽 3시에 엽떡 시켜놓고 두 입 먹고 잔 죄")
        charge_detail = st.text_area("공소 사실 요약", placeholder="예: 다음 날 먹을 일행의 기대를 저버리고 식탁 위에 방치한 혐의")
    else:
        charge_title = selected_preset
        charge_detail = PRESET_CHARGES[selected_preset]
        st.caption(charge_detail)

def init_trial(title, detail):
    st.session_state.charge_title = title
    st.session_state.charge_detail = detail
    st.session_state.turn = 1
    st.session_state.guilty_score = 70
    st.session_state.transcript_log = []
    st.session_state.jurors = {
        "logic": "이과생 배심원: 인과관계와 물리적 근거를 따져볼 준비 중입니다.",
        "empathy": "감성파 배심원: 피고인의 눈빛에서 억울함이 느껴지는지 살피고 있습니다.",
        "realist": "현실주의 배심원: 솔직히 다들 한 번쯤 해보지 않았나 고민 중입니다.",
    }
    st.session_state.verdict_status = "ONGOING"
    st.session_state.messages = []

if "charge_title" not in st.session_state:
    init_trial(charge_title, charge_detail)

with st.sidebar:
    if st.button("🔨 개정 선언 (새 재판 시작)", type="primary", use_container_width=True):
        if not api_key:
            st.warning("Gemini API Key를 먼저 입력하세요.")
        elif not charge_title.strip():
            st.warning("죄목을 입력해주세요.")
        else:
            try:
                init_trial(charge_title.strip(), charge_detail.strip() or charge_title.strip())
                with st.spinner("법정 개정 준비 중 (일시적 혼잡 시 자동 재시도)..."):
                    data, used_model = call_court_with_retry(
                        api_key=api_key,
                        prompt_text=(
                            f"사건명(죄목): {st.session_state.charge_title}\n"
                            f"공소 사실: {st.session_state.charge_detail}\n"
                            f"재판 개정 선언과 함께 검사의 첫 모두진술, 판사의 멘트, 배심원 3인의 초기 반응을 생성하세요. "
                            f"객관식 선택지는 절대 넣지 마세요."
                        ),
                        preferred_model=selected_model,
                    )
                st.session_state.guilty_score = max(0, min(100, data["guilty_score"]))
                st.session_state.jurors = {
                    "logic": data["juror_logic"],
                    "empathy": data["juror_empathy"],
                    "realist": data["juror_realist"],
                }

                opening_msg = (
                    f"### 📋 사건명: 【{st.session_state.charge_title}】\n\n"
                    f"**👨‍⚖️ 판사:** {data['judge_remark']}\n\n"
                    f"**🫵 검사:** {data['prosecutor_speech']}\n\n"
                    f"---\n"
                    f"**👥 배심원석 실시간 반응**\n"
                    f"- 🤓 **이과생:** {data['juror_logic']}\n"
                    f"- 🥺 **감성파:** {data['juror_empathy']}\n"
                    f"- 😎 **현실주의:** {data['juror_realist']}"
                )
                st.session_state.messages.append({"role": "assistant", "content": opening_msg})
                st.rerun()
            except Exception as e:
                st.error(f"개정 중 오류 발생: {e}")

    st.divider()
    st.subheader("⚖️ 실시간 법정 현황")
    rem_rounds = max(0, MAX_TURNS - st.session_state.turn + 1)
    st.write(f"**남은 변론 기회:** {rem_rounds} / {MAX_TURNS} 라운드")
    st.metric("🚨 판사의 유죄 심증", f"{st.session_state.guilty_score}%")
    st.progress(st.session_state.guilty_score / 100)

    st.divider()
    st.subheader("📜 법정 속기록 (증거 채택됨)")
    if st.session_state.transcript_log:
        for entry in st.session_state.transcript_log:
            st.caption(entry)
    else:
        st.caption("아직 기록된 피고인 진술이 없습니다.")

if not st.session_state.messages:
    st.info("👈 왼쪽 사이드바에서 죄목을 고른 뒤 **[개정 선언 (새 재판 시작)]**을 눌러주세요!")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.verdict_status == "NOT_GUILTY":
    st.balloons()
    st.success(f"🎉 **무죄 선고!** 일관된 논리로 【{st.session_state.charge_title}】 혐의를 벗었습니다! (최종 유죄 심증: {st.session_state.guilty_score}%)")
elif st.session_state.verdict_status == "GUILTY":
    st.error(f"⛓️ **유죄 확정!** 판사가 의사봉을 세 번 두드렸습니다. (최종 유죄 심증: {st.session_state.guilty_score}%)")

elif st.session_state.messages and (prompt := st.chat_input("앞선 진술과 모순되지 않게 최후의 변론을 입력하세요")):
    if not api_key:
        st.warning("Gemini API Key를 입력해주세요.")
        st.stop()

    current_round = st.session_state.turn
    st.session_state.transcript_log.append(f"[{current_round}라운드 진술] \"{prompt}\"")

    st.session_state.messages.append({"role": "user", "content": f"**🧑‍💼 피고인 변론 ({current_round}R):** {prompt}"})
    with st.chat_message("user"):
        st.markdown(f"**🧑‍💼 피고인 변론 ({current_round}R):** {prompt}")

    transcript_text = "\n".join(st.session_state.transcript_log)
    court_ctx = (
        f"[현재 재판 상태]\n"
        f"- 죄목: {st.session_state.charge_title}\n"
        f"- 공소 사실: {st.session_state.charge_detail}\n"
        f"- 현재 라운드: {current_round} / {MAX_TURNS}\n"
        f"- 현재 판사 유죄 심증: {st.session_state.guilty_score}%\n\n"
        f"[누적 법정 속기록 - 모순 대조용 전체 로그]\n"
        f"{transcript_text}\n\n"
        f"[방금 입력된 최신 변론]\n"
        f"{prompt}"
    )

    try:
        with st.spinner("검사 반박 및 판사·배심원 판정 중..."):
            result, used_model = call_court_with_retry(
                api_key=api_key,
                prompt_text=court_ctx,
                preferred_model=selected_model,
            )

        next_turn = result.get("turn")
        if not isinstance(next_turn, int) or next_turn <= current_round:
            next_turn = current_round + 1
        st.session_state.turn = next_turn

        new_score = max(0, min(100, int(result.get("guilty_score", st.session_state.guilty_score))))
        st.session_state.guilty_score = new_score

        verdict = result.get("verdict_status", "ONGOING")
        if new_score <= 15 and verdict == "ONGOING":
            verdict = "NOT_GUILTY"
        elif new_score >= 95 and verdict == "ONGOING":
            verdict = "GUILTY"
        elif st.session_state.turn > MAX_TURNS and verdict == "ONGOING":
            verdict = "GUILTY" if new_score >= 50 else "NOT_GUILTY"
        st.session_state.verdict_status = verdict

        contradiction_box = ""
        if result["contradiction_found"]:
            contradiction_box = (
                f"\n\n> 🚨 **[속기록 모순 적발!]** 검사 인용 증거: *{result['quoted_transcript']}*\n"
            )

        turn_msg = (
            f"{contradiction_box}"
            f"**🫵 검사 반박:** {result['prosecutor_speech']}\n\n"
            f"**👨‍⚖️ 판사:** {result['judge_remark']}\n\n"
            f"---\n"
            f"**👥 배심원석 실시간 반응**\n"
            f"- 🤓 **이과생:** {result['juror_logic']}\n"
            f"- 🥺 **감성파:** {result['juror_empathy']}\n"
            f"- 😎 **현실주의:** {result['juror_realist']}"
        )
        st.session_state.messages.append({"role": "assistant", "content": turn_msg})
        st.rerun()

    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")
