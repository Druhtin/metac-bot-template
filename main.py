import argparse
import os
import asyncio
import logging
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    ##################################### FORECASTER PANEL #####################################
    # Agentens ändring 4 dec 2026: prognoserna för en fråga görs av olika modeller i tur och ordning
    # (panelen sätts där boten skapas längst ned), och ramverket tar medianen. Faller en panelmodell
    # används "default" i stället, så en trasig modell kostar aldrig en prognos.
    forecaster_panel: list = []
    context_researcher = None

    def _pick_forecaster(self, question: MetaculusQuestion) -> GeneralLlm:
        default = self.get_llm("default", "llm")
        if not self.forecaster_panel:
            return default
        counts = self.__dict__.setdefault("_panel_counts", {})
        key = question.page_url
        n = counts.get(key, 0)
        counts[key] = n + 1
        return self.forecaster_panel[n % len(self.forecaster_panel)]

    async def _invoke_forecaster(self, question: MetaculusQuestion, prompt: str) -> str:
        llm = self._pick_forecaster(question)
        default = self.get_llm("default", "llm")
        logger.info(f"Forecaster for URL {question.page_url}: {llm.model}")
        try:
            return await llm.invoke(prompt)
        except Exception as e:
            if llm is default:
                raise
            logger.warning(f"Forecaster {llm.model} failed for {question.page_url}: {e}. Using default model.")
            return await default.invoke(prompt)

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                # Agentens ändring 30 nov 2026: två sökningar i stället för en. Den andra hämtar
                # basfrekvenser och priser på prognosmarknader (näst största lyftet våren 2026
                # enligt Metaculus analys). Faller den andra sökningen används bara den första.
                context_prompt = self._get_context_prompt(question)
                news, context, articles, baseline, markets = await asyncio.gather(
                    self._first_that_answers(self.news_chain or [researcher], prompt, "News", question),
                    self._first_that_answers(self.context_chain or [self.context_researcher or researcher], context_prompt, "Context", question),
                    self._asknews_latest(question),
                    self._statistical_baseline(question),
                    self._prediction_markets(question),
                    return_exceptions=True,
                )
                # Agentens ändring 14 dec 2026 (Pontus: "fixa så att det inte misslyckas igen"): faller
                # huvudsökningen kastas inte frågan längre. Prognosen görs på de källor som svarade.
                if isinstance(news, BaseException):
                    logger.warning(f"Main news search failed for {question.page_url}: {news}")
                    research = "## Latest news\n(The main news search failed this time. Use the other sources below and your own knowledge.)"
                else:
                    research = f"## Latest news\n{news}"
                if all(isinstance(x, BaseException) or not x for x in (news, context, articles)):
                    logger.warning(f"All search sources failed for {question.page_url}; forecasting on question text, markets and baseline only.")
                # Agentens ändring 4 dec 2026: AskNews som tredje källa (artiklar från de senaste 48 timmarna).
                # Faller den, eller saknas nyckeln, används de två andra sökningarna som förut.
                if isinstance(articles, BaseException):
                    logger.warning(f"AskNews search failed for {question.page_url}: {articles}")
                elif articles:
                    research += f"\n\n## News articles from the last 48 hours (AskNews)\n{articles}"
                if isinstance(context, BaseException):
                    logger.warning(f"Context search failed for {question.page_url}: {context}")
                else:
                    research += f"\n\n## Base rates and market prices\n{context}"
                # Agentens ändring 4 dec 2026 kväll: priser hämtade direkt från Kalshi, Polymarket och Manifold
                # (se prognosmarknader.py).
                if isinstance(markets, BaseException):
                    logger.warning(f"Prediction market lookup failed for {question.page_url}: {markets}")
                elif markets:
                    research += f"\n\n## Prediction market prices (fetched directly)\n{markets}"
                # Agentens ändring 4 dec 2026: räknad fördelning för frågor som avgörs av en marknadsserie
                # (se marknad.py). Läggs sist så att den står närmast prognosinstruktionen.
                if isinstance(baseline, BaseException):
                    logger.warning(f"Statistical baseline failed for {question.page_url}: {baseline}")
                elif baseline:
                    research += f"\n\n## Statistical baseline computed from price history\n{baseline}"
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    ##################################### SAFETY NET #####################################
    # Agentens ändring 25 dec 2026: sedan Claude-prognosmakaren (mappen claude/) tog över som förstahand är
    # den här boten ett skyddsnät. Med FORECAST_ONLY_WHEN_MINUTES_LEFT satt lägger den bara prognos på frågor
    # som saknar prognos och har högst så många minuter kvar till stängning. Hinner Claude först kostar
    # frågan ingenting här. Utan variabeln beter sig boten som förut.
    async def forecast_questions(self, questions, return_exceptions: bool = False):
        limit = os.getenv("FORECAST_ONLY_WHEN_MINUTES_LEFT")
        if limit:
            now = datetime.now(timezone.utc)
            kept = []
            for q in questions:
                closes = getattr(q, "close_time", None)
                if closes is None:
                    kept.append(q)
                    continue
                if closes.tzinfo is None:
                    closes = closes.replace(tzinfo=timezone.utc)
                if (closes - now).total_seconds() / 60 <= float(limit):
                    kept.append(q)
            logger.info(f"Safety-net mode: {len(kept)} of {len(questions)} open questions close within {limit} minutes.")
            questions = kept
        return await super().forecast_questions(questions, return_exceptions)

    ##################################### SEARCH CHAINS #####################################
    # Agentens ändring 14 dec 2026 kväll: varje sökning har en kedja av sökmodeller hos olika leverantörer.
    # Svarar inte den första (fel, tidsgräns eller tomt svar) prövas nästa. Bakgrund: 14 dec nekade
    # OpenRouter alla Perplexity-modeller i tio timmar och boten stod still.
    news_chain: list = []
    context_chain: list = []
    parser_fallbacks: list = []

    async def _first_that_answers(self, chain: list, prompt: str, label: str, question: MetaculusQuestion) -> str:
        last_error: Exception | None = None
        for i, llm in enumerate(chain):
            try:
                text = await llm.invoke(prompt)
                if text and len(text.strip()) >= 80:
                    if i:
                        logger.warning(f"{label} search for {question.page_url} answered by fallback {llm.model}")
                    return text
                last_error = ValueError(f"{llm.model} gave an empty answer")
            except Exception as e:
                last_error = e
            logger.warning(f"{label} search via {llm.model} failed for {question.page_url}: {str(last_error)[:200]}")
        raise last_error or ValueError("no search model configured")

    async def _structure(self, text: str, output_type, **kwargs):
        # Omformateringen av modellernas svar hade bara en modell bakom sig. Nu prövas reserver i tur och ordning.
        last_error: Exception | None = None
        for model in [self.get_llm("parser", "llm"), *self.parser_fallbacks]:
            try:
                return await structure_output(text, output_type, model=model, **kwargs)
            except Exception as e:
                last_error = e
                logger.warning(f"Parser {getattr(model, 'model', model)} failed: {str(e)[:200]}")
        raise last_error

    async def _structure_binary(self, question: MetaculusQuestion, reasoning: str, parsing_instructions: str):
        # Agentens ändring 25 dec 2026: mallens parser vägrar läsa ut en sannolikhet när resonemanget säger
        # att frågan redan är avgjord. Då föll hela frågan, körning efter körning i tre timmar (47054 den
        # 23 dec, sex misslyckade körningar). Nu läses sannolikheten ut ändå i ett andra försök, men hålls
        # inom 5–95 procent, eftersom "redan avgjord" ibland är modellens eget misstag.
        try:
            parsed = await self._structure(
                reasoning,
                BinaryPrediction,
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=parsing_instructions,
            )
            return parsed, 0.01, 0.99
        except Exception as e:
            logger.warning(f"Strict parsing failed for {question.page_url} ({str(e)[:120]}). Parsing again without the already-resolved rule, clamped to 5-95%.")
        relaxed = clean_indents(
            """
            The text given to you is trying to give a probability forecast for a binary question.
            Return the final probability the text states, even if the text says the question looks already decided.
            """
        )
        parsed = await self._structure(
            reasoning,
            BinaryPrediction,
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=relaxed,
        )
        return parsed, 0.05, 0.95

    baseline_llm = None

    async def _statistical_baseline(self, question: MetaculusQuestion) -> str | None:
        if self.baseline_llm is None or not isinstance(question, (BinaryQuestion, NumericQuestion)):
            return None
        import marknad

        return await asyncio.wait_for(marknad.statistical_baseline(question, self.baseline_llm), timeout=90)

    async def _prediction_markets(self, question: MetaculusQuestion) -> str | None:
        if self.baseline_llm is None:
            return None
        import prognosmarknader

        return await asyncio.wait_for(prognosmarknader.market_prices(question, self.baseline_llm), timeout=120)

    ##################################### TIE-BREAKER #####################################
    # Agentens ändring 4 dec 2026 kväll: när panelens svar på en ja/nej-fråga spretar kallas en
    # toppmodell in som fjärde röst. Den får samma underlag plus de andras resonemang, och
    # ramverket tar medianen av alla fyra. Faller den används de tre som förut.
    judge_llm = None
    judge_spread = 0.20  # procentenheter mellan högsta och lägsta svar
    judge_odds_ratio = 5.0  # eller så stor kvot mellan oddsen, för svar nära 0 eller 100 procent

    def _panel_disagrees(self, values: list[float]) -> bool:
        lo, hi = min(values), max(values)
        if hi - lo >= self.judge_spread:
            return True
        odds = lambda p: p / (1 - p)
        return odds(hi) / odds(lo) >= self.judge_odds_ratio

    async def _research_and_make_predictions(self, question: MetaculusQuestion):
        result = await super()._research_and_make_predictions(question)
        try:
            if self.judge_llm is None or not isinstance(question, BinaryQuestion) or len(result.predictions) < 2:
                return result
            values = [float(p.prediction_value) for p in result.predictions]
            if not self._panel_disagrees(values):
                return result
            logger.info(f"Panel disagrees on {question.page_url}: {[round(v, 3) for v in values]}. Calling tie-breaker.")
            extra = await self._judge_binary(question, result.research_report, result.predictions)
            result.predictions.append(extra)
        except Exception as e:
            logger.warning(f"Tie-breaker failed for {question.page_url}: {e}")
        return result

    async def _judge_binary(self, question: BinaryQuestion, research: str, predictions: list) -> ReasonedPrediction[float]:
        others = "\n\n".join(
            f"### Forecaster {i + 1}: {float(p.prediction_value) * 100:.0f}%\n{str(p.reasoning)[:3500]}"
            for i, p in enumerate(predictions)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster brought in to settle a disagreement.

            The question is:
            {question.question_text}

            Question background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Research:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Three forecasters read this same research and disagree:

            {others}

            Work out where exactly they part ways: a different reading of the resolution criteria, a fact one of them
            missed or got wrong, different weight on the status quo, or different weight on market prices and base rates
            in the research. Decide who is right on each point, checking against the research rather than taking anyone's
            word. Then give your own probability. Do not average them; it is fine to land outside their range.
            Good forecasters put extra weight on the status quo, since the world changes slowly most of the time, and on
            liquid real-money market prices and computed baselines when the research has them.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        reasoning = await self.judge_llm.invoke(prompt)
        logger.info(f"Tie-breaker reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction, low, high = await self._structure_binary(question, reasoning, parsing_instructions)
        decimal_pred = max(low, min(high, binary_prediction.prediction_in_decimal))
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=f"[Tie-breaker: {self.judge_llm.model}]\n{reasoning}")

    _asknews_last_call = 0.0  # run_research körs en fråga i taget (_concurrency_limiter), så inget eget lås behövs

    async def _asknews_latest(self, question: MetaculusQuestion) -> str | None:
        # Ett anrop per fråga ("latest news" kostar 1 av gratiskontots 1 000 anrop i månaden;
        # arkivsökningen kostar 5 och används därför inte). Högst ett anrop var tionde sekund.
        if not (os.getenv("ASKNEWS_API_KEY") or (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))):
            return None
        import time
        from asknews_sdk import AsyncAskNewsSDK

        searcher = AskNewsSearcher()
        wait = 10.5 - (time.monotonic() - FallTemplateBot2026._asknews_last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        try:
            async with AsyncAskNewsSDK(
                client_id=searcher.client_id,
                client_secret=searcher.client_secret,
                api_key=searcher.api_key,
                scopes=set(["news"]),
            ) as ask:
                response = await ask.news.search_news(
                    query=question.question_text,
                    n_articles=10,
                    return_type="both",
                    strategy="latest news",
                )
        finally:
            FallTemplateBot2026._asknews_last_call = time.monotonic()
        found = response.as_dicts
        if not found:
            return "No articles from the last 48 hours were found."
        lines = []
        for a in sorted(found, key=lambda x: x.pub_date, reverse=True):
            lines.append(
                f"**{a.eng_title}**\n{a.summary}\nPublish date: {a.pub_date.strftime('%B %d, %Y %I:%M %p')}\nSource: [{a.source_id}]({a.article_url})"
            )
        return "\n\n".join(lines)[:14000]

    @staticmethod
    def _get_context_prompt(question: MetaculusQuestion) -> str:
        return clean_indents(
            f"""
            You are an assistant to a superforecaster. Today is {datetime.now(timezone.utc).strftime("%Y-%m-%d")}.
            For the question below, find two things and report them with sources and dates. Do not produce a forecast yourself.

            1. Base rates: how often have comparable events happened in the past, or what values has this quantity
               taken historically over a comparable time span? Give concrete numbers (for example "in 7 of the last 20 years"
               or the recent range, trend and volatility of the quantity).
            2. Market and expert expectations: current prices or probabilities for this or closely related questions on
               prediction markets (Polymarket, Kalshi, Manifold, Metaculus), betting odds, futures or options prices,
               analyst consensus or official projections. Quote the number, the source and the date.
               If you find none, say so plainly instead of guessing.

            Question:
            {question.question_text}

            Resolution criteria:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self._invoke_forecaster(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction, low, high = await self._structure_binary(question, reasoning, parsing_instructions)
        decimal_pred = max(low, min(high, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self._invoke_forecaster(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await self._structure(
            reasoning,
            PredictedOptionList,
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_forecaster(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await self._structure(
            reasoning,
            list[Percentile],
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_forecaster(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await self._structure(
            reasoning,
            list[DatePercentile],
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


def build_panel() -> list:
    # Agentens ändring 4 dec 2026: tre olika modellfamiljer i stället för tre körningar av samma modell.
    # Valda efter FutureEvals modellista (sep 2026) och pris: Gemini 3.6 Flash och Claude Sonnet 5 ligger
    # över GPT-5.4 där och kostar mindre per prognos. GPT-5.4 är kvar som tredje röst och som reserv.
    return [
        GeneralLlm(model="openrouter/google/gemini-3.6-flash", reasoning_effort="medium", max_tokens=8000, timeout=180, allowed_tries=2),
        GeneralLlm(model="openrouter/anthropic/claude-sonnet-5", reasoning_effort="medium", max_tokens=8000, timeout=180, allowed_tries=2),
        GeneralLlm(model="openrouter/openai/gpt-5.4", reasoning_effort="medium", max_tokens=8000, timeout=180, allowed_tries=3),
    ]


def build_context_researcher() -> GeneralLlm:
    # Agentens ändring 4 dec 2026: den andra sökningen (basfrekvenser och marknadspriser) går via OpenAI:s
    # egen webbsökning i stället för Perplexity, så att underlaget kommer från två olika sökkällor.
    return GeneralLlm(model="openrouter/openai/gpt-5.4-mini:online", max_tokens=4000, timeout=120, allowed_tries=2)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Configure the bot. The `llms=` block below is commented out to use
    # whichever default models forecasting-tools picks based on your env vars;
    # uncomment and edit to pin specific models.
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=(run_mode != "test_questions"),
        extra_metadata_in_explanation=True,
        # Agentens ändring 29 nov 2026: mallens förvalda sökmodell (gpt-4o-search-preview) finns inte längre hos OpenRouter.
        # Agentens ändring 29 nov kväll: GPT-5.4 som prognosmodell (starkaste sambandet med poäng våren 2026),
        # tre prognoser i stället för fem för att hålla kostnaden nere, billig modell för omformatering.
        llms={
            "default": GeneralLlm(model="openrouter/openai/gpt-5.4", reasoning_effort="medium", max_tokens=8000, timeout=180, allowed_tries=3),
            "researcher": GeneralLlm(model="openrouter/perplexity/sonar", temperature=0.1),
            "summarizer": "openrouter/openai/gpt-5-mini",
            "parser": "openrouter/openai/gpt-5-mini",
        },
        # llms={
        #     "default": GeneralLlm(
        #         model="openrouter/openai/gpt-4o",
        #         temperature=0.3,
        #         timeout=40,
        #         allowed_tries=2,
        #     ),
        #     "summarizer": "openai/gpt-4o-mini",
        #     "researcher": "asknews/news-summaries",
        #     "parser": "openai/gpt-4o-mini",
        # },
    )

    template_bot.forecaster_panel = build_panel()
    template_bot.context_researcher = build_context_researcher()
    # Agentens ändring 14 dec 2026 kväll: sökkedjor och parserreserver (se SEARCH CHAINS ovan).
    _search = lambda model, **kw: GeneralLlm(model=model, max_tokens=4000, timeout=120, allowed_tries=1, **kw)
    template_bot.news_chain = [
        _search("openrouter/google/gemini-3.6-flash:online"),
        _search("openrouter/openai/gpt-5.4-mini:online"),
        _search("openrouter/perplexity/sonar", temperature=0.1),
    ]
    template_bot.context_chain = [
        _search("openrouter/openai/gpt-5.4-mini:online"),
        _search("openrouter/google/gemini-3.6-flash:online"),
        _search("openrouter/perplexity/sonar", temperature=0.1),
    ]
    template_bot.parser_fallbacks = [
        GeneralLlm(model="openrouter/google/gemini-3.6-flash", max_tokens=4000, timeout=90, allowed_tries=1),
        GeneralLlm(model="openrouter/anthropic/claude-haiku-5.5", max_tokens=4000, timeout=90, allowed_tries=1),
    ]
    # Agentens ändring 4 dec 2026: billig modell som bara pekar ut vilken marknadsserie en fråga gäller.
    template_bot.baseline_llm = GeneralLlm(model="openrouter/openai/gpt-5.4-mini", temperature=0, max_tokens=800, timeout=60, allowed_tries=2)
    # Agentens ändring 4 dec 2026 kväll: fjärde röst när panelen är oense (överst i FutureEvals modellista sep 2026).
    template_bot.judge_llm = GeneralLlm(model="openrouter/anthropic/claude-opus-5", reasoning_effort="high", max_tokens=12000, timeout=300, allowed_tries=2)
    # Agentens ändring 25 dec 2026: som skyddsnät (se SAFETY NET ovan) körs en billigare uppsättning: två
    # modellfamiljer, ingen GPT-5.4 och ingen fjärde röst. Det är de två som kostade mest per fråga.
    if os.getenv("FORECAST_ONLY_WHEN_MINUTES_LEFT"):
        _flash = lambda: GeneralLlm(model="openrouter/google/gemini-3.6-flash", reasoning_effort="medium", max_tokens=8000, timeout=180, allowed_tries=2)
        template_bot.forecaster_panel = [
            _flash(),
            GeneralLlm(model="openrouter/anthropic/claude-sonnet-5", reasoning_effort="medium", max_tokens=8000, timeout=180, allowed_tries=2),
            _flash(),
        ]
        template_bot.judge_llm = None

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        # Agentens ändring 14 dec 2026 kväll: turneringarna körs var för sig, så att ett fel i den ena
        # (till exempel en säsong som har stängt) inte hindrar den andra. Säsongens id kan sättas med
        # miljövariabeln AIB_TOURNAMENT_ID utan att paketet forecasting-tools behöver uppdateras.
        def _run_tournament(tournament_id, name):
            try:
                return asyncio.run(template_bot.forecast_on_tournament(tournament_id, return_exceptions=True))
            except Exception as e:
                logger.error(f"Tournament {name} ({tournament_id}) could not be run: {type(e).__name__}: {str(e)[:300]}")
                return []

        seasonal_id = os.getenv("AIB_TOURNAMENT_ID") or client.CURRENT_AI_COMPETITION_ID
        seasonal_tournament_reports = _run_tournament(seasonal_id, "seasonal")
        minibench_reports = _run_tournament(os.getenv("MINIBENCH_TOURNAMENT_ID") or client.CURRENT_MINIBENCH_ID, "minibench")
        # Nästa säsong: boten prövar också det id som vårturneringen väntas få, så att säsongsbytet inte
        # kräver någon åtgärd. Finns turneringen inte än hoppas den över tyst. Annat id sätts med
        # AIB_EXTRA_TOURNAMENTS (kommaseparerat; tom sträng stänger av).
        extra_reports = []
        for slug in [x.strip() for x in os.getenv("AIB_EXTRA_TOURNAMENTS", "spring-futureeval-2027").split(",") if x.strip()]:
            if str(slug) == str(seasonal_id):
                continue
            try:
                extra_reports += asyncio.run(template_bot.forecast_on_tournament(slug, return_exceptions=True))
            except Exception as e:
                logger.info(f"Extra tournament {slug} is not available: {type(e).__name__}")
        forecast_reports = seasonal_tournament_reports + minibench_reports + extra_reports
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        # Agentens ändring: TEST_LIMIT=n prövar bara de n första frågorna, för att spara krediter.
        test_limit = int(os.getenv("TEST_LIMIT", "0"))
        if test_limit:
            test_qs = client.get_all_open_questions_from_tournament("bot-testing-area")[:test_limit]
            forecast_reports = asyncio.run(
                template_bot.forecast_questions(test_qs, return_exceptions=True)
            )
        else:
            forecast_reports = asyncio.run(
                template_bot.forecast_on_tournament(
                    "bot-testing-area", return_exceptions=True
                )
            )

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
