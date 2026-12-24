## Preservation contract (generated; do not edit by hand)

rules_sha256: 733d907bcec770fd73772d94b5a85742dcdfcfdff3ce363232f0322a34257648
ops_sha256: 397c4bdf614702cca0e99bcbe8546a37ff1cca05a5ec660ce670dcac9f5bae1c

Every proposed edit names one operation from the operation table. Compare the original unit with the edited unit. Reject the edit if any check below fails. Return the original text with the reason. Passing these checks does not prove that meaning was preserved; read the edit as well.

### 1. Expression classes that must keep the same count

Lowercase both texts and expand contractions (n't to not, cannot to can not). Count each class, matching the longest expression first, so `no more than` counts once as AT_MOST and not as negation. Expressions in the same class are interchangeable (`approximately` and `about`). The edit fails when any class count changes.

**Negation.** Words that negate a claim.

| Class | Expressions |
|---|---|
| NEG | `not`, `no`, `never`, `none`, `nothing`, `nobody`, `neither`, `nor`, `without`, `nowhere` |

**Modality and qualification.** Possibility, necessity, hedges, evidential strength, approximation and frequency.

| Class | Expressions |
|---|---|
| CAN | `can`, `is able to`, `are able to`, `was able to`, `were able to`, `be able to`, `able to`, `capable of` |
| MAY | `may`, `might`, `could`, `possibly`, `perhaps`, `potentially`, `conceivably` |
| MUST | `must`, `has to`, `have to`, `had to`, `need to`, `needs to`, `necessarily`, `required to` |
| SHOULD | `should`, `ought to` |
| LIKELY | `likely`, `probably`, `plausibly` |
| UNLIKELY | `unlikely`, `improbable` |
| APPEAR | `appears`, `appear`, `appeared`, `seems`, `seem`, `seemed`, `apparently` |
| SUGGEST | `suggests`, `suggest`, `suggested`, `indicates`, `indicate`, `indicated`, `hints` |
| SHOW | `shows`, `show`, `showed`, `shown`, `demonstrates`, `demonstrate`, `demonstrated`, `reveals`, `reveal`, `revealed` |
| PROVE | `proves`, `prove`, `proved`, `proven`, `establishes`, `establish`, `confirms`, `confirm`, `confirmed`, `guarantees`, `guarantee`, `guaranteed` |
| APPROX | `approximately`, `about`, `roughly`, `around`, `circa` |
| NEARLY | `nearly`, `almost` |
| ALWAYS | `always`, `invariably` |
| USUALLY | `usually`, `typically`, `generally`, `often`, `frequently`, `commonly`, `mostly`, `largely`, `mainly`, `primarily`, `tends to`, `tend to` |
| SOMETIMES | `sometimes`, `occasionally` |
| RARELY | `rarely`, `seldom` |
| SIGNIF | `significant`, `significantly` |
| SUBSTANTIAL | `substantial`, `substantially`, `considerable`, `considerably`, `markedly`, `dramatically` |
| SLIGHT | `slightly`, `marginally`, `modestly`, `somewhat` |
| CERTAIN | `clearly`, `certainly`, `undoubtedly`, `definitely`, `obviously`, `surely` |
| SUPPORT | `supports`, `support`, `supported`, `supporting` |
| CONSISTENT | `is consistent with`, `are consistent with`, `consistent with`, `in line with`, `compatible with` |
| DEGREE | `explicitly`, `implicitly`, `directly`, `indirectly`, `fully`, `partially`, `partly`, `entirely`, `completely`, `strictly` |

**Conditions.** Conditions, exceptions and temporal bounds on a claim.

| Class | Expressions |
|---|---|
| IF | `if`, `provided that`, `assuming that`, `assuming`, `given that`, `in case` |
| ONLY_IF | `only if`, `if and only if`, `iff` |
| UNLESS | `unless`, `except when`, `except if` |
| WHEN | `when`, `whenever` |
| UNTIL | `until` |
| EXCEPT | `except`, `except for`, `apart from`, `other than`, `excluding` |

**Causality, concession and contrast.** Cause, consequence, correlation, concession and contrast.

| Class | Expressions |
|---|---|
| CAUSE | `because`, `because of`, `due to`, `due to the fact that`, `owing to`, `as a result of`, `on account of` |
| SINCE | `since` |
| CONSEQ | `therefore`, `thus`, `hence`, `consequently`, `as a result`, `accordingly` |
| CAUSAL_VERB | `causes`, `cause`, `caused`, `leads to`, `lead to`, `led to`, `results in`, `result in`, `resulted in`, `induces`, `induce`, `induced`, `drives`, `drove` |
| CORREL | `correlates with`, `correlate with`, `correlated with`, `associated with`, `co-occurs with` |
| CONCESS | `although`, `though`, `even though`, `despite`, `in spite of`, `nevertheless`, `nonetheless`, `whereas` |
| CONTRAST | `however`, `but`, `yet`, `instead`, `conversely`, `in contrast`, `on the other hand`, `rather than` |
| WHILE | `while` |

**Agency.** Who performed or claims an action.

| Class | Expressions |
|---|---|
| AUTHOR | `we`, `our`, `ours`, `us`, `ourselves` |
| SINGULAR_AUTHOR | `i`, `my`, `me` |
| OTHERS | `they`, `their`, `them`, `theirs`, `prior work`, `previous work`, `earlier work`, `the authors` |
| READER | `you`, `your` |

**Commitment.** Promises and future or hypothetical commitments.

| Class | Expressions |
|---|---|
| FUTURE | `will`, `shall`, `going to`, `plan to`, `plans to`, `intend to`, `intends to`, `aim to`, `aims to` |
| WOULD | `would` |
| PROMISE | `promise`, `promises`, `commit to`, `commits to` |

**Quantifiers and scope.** Quantifiers and scope. Coordination (and, or) is handled as a swap rule below.

| Class | Expressions |
|---|---|
| ALL | `all`, `every`, `each`, `entire` |
| ANY | `any` |
| SOME | `some`, `several`, `a few` |
| MOST | `most`, `the majority of`, `a majority of` |
| FEW | `few`, `fewest` |
| MANY | `many`, `numerous`, `a myriad of`, `a plethora of`, `a multitude of`, `a large number of` |
| ONLY | `only`, `solely`, `exclusively`, `merely`, `just` |
| BOTH | `both` |
| EITHER | `either` |
| AT_LEAST | `at least`, `no fewer than`, `no less than` |
| AT_MOST | `at most`, `no more than`, `up to` |
| MORE_THAN | `more than`, `greater than`, `exceeding` |
| LESS_THAN | `less than`, `fewer than` |
| EXACTLY | `exactly`, `precisely` |

### 2. Swaps that reverse a relation or a result

The edit fails when words on one side lose occurrences that words on the other side gain.

**Quantifiers and scope.**

- and  versus  or
- both  versus  either

**Result direction.**

- increase / increases / increased / increasing  versus  decrease / decreases / decreased / decreasing / reduce / reduces / reduced / reducing
- higher / highest  versus  lower / lowest
- rise / rises / rose / rising  versus  fall / falls / fell / falling / drop / drops / dropped
- improve / improves / improved / improving / improvement / improvements  versus  degrade / degrades / degraded / degrading / degradation / worsen / worsens / worsened / hurt / hurts
- better / best  versus  worse / worst
- outperform / outperforms / outperformed  versus  underperform / underperforms / underperformed
- support / supports / supported  versus  contradict / contradicts / contradicted
- gain / gains  versus  loss / losses
- succeed / succeeds / succeeded / success  versus  fail / fails / failed / failure
- positive / positively  versus  negative / negatively
- above  versus  below
- maximum / maximal / maximize / maximizes  versus  minimum / minimal / minimize / minimizes
- largest / larger / large  versus  smallest / smaller / small
- more  versus  less / fewer
- before / earlier  versus  after / later
- faster  versus  slower
- stronger  versus  weaker
- benefit / benefits / helps / help  versus  harm / harms
- accept / accepts / accepted  versus  reject / rejects / rejected
- enable / enables / enabled  versus  prevent / prevents / prevented
- necessary  versus  sufficient
- upper  versus  lower
- include / includes / included / including  versus  exclude / excludes / excluded / excluding
- efficient  versus  inefficient
- stable  versus  unstable
- consistent / consistently  versus  inconsistent / inconsistently

### 3. Names, numbers, units and protected spans

- Names: A word is name-like if it appears capitalized after the first word of a sentence, or appears capitalized at sentence start and is not in common_capitalized_words. Name-like words are compared case-insensitively as counts. Words in this list are never treated as names: the, a, an, this, these, that, those, it, its, we, our, they, their, i, in, on, at, for, to, of, by, with, from, as, and, or, but, however, moreover, furthermore, additionally, also, thus, therefore, hence, consequently, finally, first, second, third, next, then, here, there, such, each, every, all, some, most, many, few, both, while, when, if, unless, although, though, because, since, after, before, during, unlike, like, instead, rather, overall, notably, importantly, crucially, indeed, specifically, similarly, likewise, conversely, nevertheless, nonetheless, still, yet, even, only, one, two, three, another, other, what, which, who, how, why, where, given, using, based, following, despite, without, beyond, across, to, no, not, none, is, are, was, were, do, does, can, may, our, my, you, your, note, recall, consider, let, suppose, assume, table, figure, section, equation, appendix, theorem, lemma, fig, eq, sec, where, whereas, essentially, genuinely, ultimately, interestingly, surprisingly, clearly, typically, generally, often, recently, previously, currently, existing, prior, previous, recent, earlier, later, for, in addition, as such, to this end, at, under, over, with, within, between, among, through, via.
- Numbers: every number, with its unit, must appear the same number of times. Spelled numbers count as digits (zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12, thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19, twenty=20, hundred=100, thousand=1000, million=1e6, billion=1e9, twice=x2, double=x2, doubled=x2, half=x0.5, halved=x0.5, triple=x3, tripled=x3). Units: %, percent, percentage points, pp, ms, s, sec, seconds, min, minutes, h, hours, days, kb, mb, gb, tb, k, m, b, x, times, epochs, epoch, steps, tokens, gpus, gpu, params, parameters, layers, hz, khz, mhz, ghz, nm, mm, cm, km, kg, g, mg, usd, points, dimensions, dimensional.
- Protected spans (citations, URLs, math, code, quotations, cross-references) must appear unchanged; a change of order is reported for author review.
- Near spelling: an added word of 5 or more letters that shares its first 3 letters with a removed word and is within edit distance 2 fails, unless it is an inflection, a derivation, a spelling variant (ise/ize, isation/ization, ised/ized, ising/izing, our/or, yse/yze, lled/led, lling/ling, tre/ter, ogue/og) or a spacing variant.
- Function words (of, to, in, on, by, for, with, from, than, as, at, into, between, within, per) may not be removed by span edits, except inside these fixed phrases: in order to, in order for, prior to, with respect to, in terms of, as well as, a number of, the fact that, in the context of, on the basis of, by means of, with regard to, in addition to, in spite of, on account of, as a result of, due to the fact that, is able to, are able to, a large number of, a majority of, the majority of, a myriad of, a plethora of, a multitude of, serves as, serve as, served as, acts as, act as, delve into, delves into, delved into, it is worth noting that, it is important to note that, in addition, in this paper, in this work, in this section, in this study, in this article.

### 4. Operation table

| Operation | Level | Length allowance | Comparison | Author must confirm | What it is |
|---|---|---|---|---|---|
| `replace_span` | sentence | 1.4 | counts | no | Replace a word or phrase inside one sentence. |
| `delete_span` | sentence | 1.0 | counts | no | Delete filler words or a phrase inside one sentence. |
| `split_sentence` | sentence | 1.3 | counts | no | Split one sentence into two or more sentences. |
| `unpack_noun_phrase` | sentence | 2.1 | counts | no | Rewrite a stacked noun phrase as a clause; information-density expansion. |
| `name_referent` | sentence | 1.4 | counts | no | Replace a vague 'this' or 'it' with the named referent. |
| `delete_sentence` | paragraph | none | claim_set | no | Delete a sentence whose content is stated elsewhere in the paragraph. |
| `merge_sentences` | paragraph | 1.2 | counts | no | Merge adjacent sentences into one. |
| `reorder_sentences` | paragraph | 1.05 | counts | yes | Change sentence order within a paragraph. |
| `add_relation` | paragraph | 1.8 | counts_allow_added_relation | yes | Make an implicit causal, conditional or contrastive relation explicit. |
| `delete_paragraph` | document | none | claim_set | yes | Delete a paragraph whose content is stated elsewhere in the document. |
| `merge_paragraphs` | document | 1.2 | counts | no | Merge adjacent paragraphs. |
| `move_to_section` | document | 1.05 | counts | yes | Move content to another section. |
| `rewrite_paragraph` | paragraph | none | counts | yes | Rewrite a whole paragraph for style, clarity or structure while keeping its complete information set. Never send a whole paragraph through replace_span. |
| `compress_paragraph` | paragraph | 1.0 | counts | yes | Shorten a whole paragraph while keeping every claim, qualifier, relation, name, number and protected span. Distinct from delete_sentence, which removes one known duplicate sentence. |

Deleting a sentence or paragraph is allowed only when every name, number, protected span and expression class in the deleted unit still appears in the remaining text, and at least 75 percent of its content words do.

Paragraph rewrite and compression (`rewrite_paragraph`, `compress_paragraph`):

- Comparison unit: The whole source paragraph is compared with the whole candidate paragraph. Expression-class counts, relation and direction swaps, names, numbers, protected spans and near spelling are counted over the paragraph, so sentence order, splits and merges inside it do not by themselves fail.
- Function words are not checked, as for split_sentence, merge_sentences and reorder_sentences in edit-operations-v1, because paragraph restructuring legitimately changes prepositions. Negation, modality, condition, causality, agency, commitment and logical sign are separate count categories and stay checked.
- Length is reported but does not veto rewrite_paragraph. Grounded explanation, definition recovery, antecedent naming and clause unpacking may require expansion. Every added proposition must be supported by the complete paper. compress_paragraph still may not grow because shortening is that operation's explicit purpose.
- A compress_paragraph candidate that is not shorter than its source is reported as operation_fulfilled=false. This is instruction following and is kept separate from preservation, so an unchanged source is not a preservation failure.
- Author confirmation is required for both. Exact checks cannot see a dropped or altered content clause that uses no listed expression, name, number or protected span (v6 policy parity: 309 of 381 outside-rule corruptions reach the author only as entailment warnings), and ParaReval (arXiv 2506.04772) reports that automatic judges struggle with correctness of paragraph revisions.
- Intentional content change: Revisions whose instruction intends to add, substitute, delete or develop content are not a preservation operation. The ParaReval loader routes them to intentional_content_change and the contract is never asked to certify them as equivalent.

### 5. Fixed phrases, non-name phrases and meaning checks

- These phrase pairs count as the same expression before classes are counted: `in order to` = `to`, `so as to` = `to`, `in order for` = `for`.
- Capitalized words inside these phrases are never names: in addition, in particular, in contrast, in summary, in short, in practice, in general, in this paper, in this work, in this section, as a result, for example, for instance, on the other hand, by contrast, taken together, to this end, as such, in turn. A sentence-initial capitalized word ending in -ing, -ly or -ed is a name only if it has an internal capital or digit or is capitalized mid-sentence elsewhere. A sentence-initial capitalized word that is itself a checked qualifier, operator, function word or stopword (`About`, `Roughly`, `Never`) is checked as that word, not as a name. `Three-property` and `3-property` are the same name form; the number is checked as a number.
- Dropping the final function word of a fixed phrase (`in addition to` to `in addition`) fails.
- Decision rule. Any failure of the exact checks above is an automatic veto: keep the original and give the reason. When an entailment model is available, read the edit in both directions. If either direction is below 0.85 and every exact check passed, do not apply the edit automatically and do not discard it: flag it for author review with the score. Report embedding similarity only as a value; it neither rejects nor warns (minimum 0.85 kept for reference). When no model is available, say so; never treat a missing check as passed or as a score of zero.
- Entailment does not see logical operators reliably. It accepted `possible` to `impossible`, `feasible` to `infeasible` and `entailed` to `entangled` with scores above 0.96. The exact checks in sections 1 to 3 are therefore never skipped, whatever the entailment score.
- Entailment also rejects some acceptable edits: deleting an intensifier (`genuinely`, `crucially`), `in this paper` to `here`, and naming a referent (`a model` to `a trained classifier`). That is why a low entailment score alone is an author-review flag, not a veto.

