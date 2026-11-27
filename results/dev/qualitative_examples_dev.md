# Qualitative examples (val queries)

Reranking changed the first relevant rank for 308 of 1000 queries: 123 improved, 185 got worse.

## Dense retrieval finds it, BM25 misses it

The labelled duplicate is not in BM25's top 10 but is ranked first by dense retrieval.

*48 queries match.*

**Query:** What is the difference between wires and cables?

- Relevant (rank 1 in MPNet): What is difference between wire and cable?
- Top 3 retrieved by MPNet:
  1. What is difference between wire and cable? (relevant)
  2. What are wires?
  3. What is wire?

*BM25 first relevant rank: not in top 50; MPNet: 1; word overlap 0.50*

**Query:** What are some important statistics concepts for data science?

- Relevant (rank 1 in MPNet): What statistical terms, topics or concepts do I need to understand prior to learning Data Science?
- Top 3 retrieved by MPNet:
  1. What statistical terms, topics or concepts do I need to understand prior to learning Data Science? (relevant)
  2. What statistics should I know to do data science?
  3. How do data scientists use statistics?

*BM25 first relevant rank: 26; MPNet: 1; word overlap 0.20*

**Query:** Why can't humans ever stay perfectly still?

- Relevant (rank 1 in MPNet): Why can't human keep still?
- Top 3 retrieved by MPNet:
  1. Why can't human keep still? (relevant)
  2. Is it possible to stand still in outer space?
  3. Why do we walk?

*BM25 first relevant rank: not in top 50; MPNet: 1; word overlap 0.40*

**Query:** Do college rankings really matter?

- Relevant (rank 1 in MPNet): Does college ranking matter?
- Top 3 retrieved by MPNet:
  1. Does college ranking matter? (relevant)
  2. Do university rankings really matter?
  3. Does university ranking really matter?

*BM25 first relevant rank: 12; MPNet: 1; word overlap 0.29*

**Query:** How do you make instrumentals?

- Relevant (rank 1 in MPNet): How do I make an instrumental?
- Top 3 retrieved by MPNet:
  1. How do I make an instrumental? (relevant)
  2. How do you produce a musical?
  3. How is music composed and improvise?

*BM25 first relevant rank: not in top 50; MPNet: 1; word overlap 0.38*

## The cross-encoder fixes the ranking

The duplicate was not ranked first by MPNet but is ranked first after reranking.

*70 queries match.*

**Query:** How many days does it take a PAN card to arrive after printing?

- Relevant (rank 1 in MPNet+CE@50): How many days will it take to dispatch pan card after application has received at income tax office for further processing?
- Top 3 retrieved by MPNet+CE@50:
  1. How many days will it take to dispatch pan card after application has received at income tax office for further processing? (relevant)
  2. How many days it may take to get pan card after applying from minor to major correction?
  3. How many days will it take for me to receive a PAN card from IT Department ,provided all my documents have been verified by NSDL?

*MPNet first relevant rank: 5; MPNet+CE@50: 1; word overlap 0.36*

**Query:** How do you forget bad memories and move on?

- Relevant (rank 1 in MPNet+CE@50): How do I forget a bad memory?
- Top 3 retrieved by MPNet+CE@50:
  1. How do I forget a bad memory? (relevant)
  2. How can I forget a bad memory?
  3. How do I forget my past and move on?

*MPNet first relevant rank: 23; MPNet+CE@50: 1; word overlap 0.33*

**Query:** What Language should I learn first? Spanish, Russian or French?

- Relevant (rank 1 in MPNet+CE@50): Should I learn Spanish, French, or Russian as a second language and why?
- Top 3 retrieved by MPNet+CE@50:
  1. Should I learn Spanish, French, or Russian as a second language and why? (relevant)
  2. Which language should I learn first between French, Italian and Spanish?
  3. Which language should I learn with Spanish: French or Russian? Why?

*MPNet first relevant rank: 2; MPNet+CE@50: 1; word overlap 0.53*

**Query:** Does Hillary Clinton have any specific proposals to help the economy?

- Relevant (rank 1 in MPNet+CE@50): How would Hillary Clinton help the economy as President?
- Top 3 retrieved by MPNet+CE@50:
  1. How would Hillary Clinton help the economy as President? (relevant)
  2. Would the US economy improve with Hillary Clinton's or Donald Trump's campaign proposals?
  3. Does Hillary Clinton have plans to reduce the deficit?

*MPNet first relevant rank: 2; MPNet+CE@50: 1; word overlap 0.33*

**Query:** Does music serve any evolutionary purpose?

- Relevant (rank 1 in MPNet+CE@50): Does music provide any evolutionary advantages?
- Top 3 retrieved by MPNet+CE@50:
  1. Does music provide any evolutionary advantages? (relevant)
  2. What is the evolutionary significance of music?
  3. What evidence can be used to reconstruct the evolution of music?

*MPNet first relevant rank: 2; MPNet+CE@50: 1; word overlap 0.50*

## The cross-encoder breaks a correct ranking

The duplicate was ranked first by MPNet but falls lower after reranking.

*125 queries match.*

**Query:** If light is energy why doesn't it have mass?

- Relevant (rank 4 in MPNet+CE@50): Why does light have no mass?
- Top 3 retrieved by MPNet+CE@50:
  1. If light has zero mass, then as per this [math]E=mc^2[/math], light must have zero energy. Is it so?
  2. If light has no mass, and mass is energy, how does light carry energy? If light has no mass, and momentum is mass multiplied by velocity, how does light carry momentum?
  3. Does Light attract Light? Light is energy therefore E=mc^2. If it has mass it has gravity?

*MPNet first relevant rank: 1; MPNet+CE@50: 4; word overlap 0.33*

**Query:** How do I quit my job?

- Relevant (rank 10 in MPNet+CE@50): What is the best way to quit my job?
- Relevant (rank 16 in MPNet+CE@50): What is the best way to quit a job?
- Top 3 retrieved by MPNet+CE@50:
  1. Career Advice: How do I quit the job that I had accepted with lot of hope but it turned out to be some thing else once after I joined the company?
  2. I want to quit my new job. I am not happy at all. But it's been only 2 weeks. What should I do?
  3. I am finally quitting the job I hate! (Yay) anyways I'm new here, how did you guys quit your job? Do you have to write some sort of application or so?

*MPNet first relevant rank: 1; MPNet+CE@50: 10; word overlap 0.20*

**Query:** What are the pros of industrial agriculture?

- Relevant (rank 7 in MPNet+CE@50): What are the advantages of industrial agriculture?
- Top 3 retrieved by MPNet+CE@50:
  1. What are pros and cons of replacing the agriculture sector with the industrial sector in India, as most youth are not willing to opt for agriculture?
  2. What are the pros and cons of agriculture?
  3. What are the pros and cons of industrial urbanization?

*MPNet first relevant rank: 1; MPNet+CE@50: 7; word overlap 0.75*

**Query:** What is it like to work in different parts of the world?

- Relevant (rank 2 in MPNet+CE@50): What is it like to work as an expatriate in different parts of the world?
- Top 3 retrieved by MPNet+CE@50:
  1. What is it like for an Indian to work in different parts of the world?
  2. What is it like to work as an expatriate in different parts of the world? (relevant)
  3. What is it like for an Indian to live and work in other parts of the world?

*MPNet first relevant rank: 1; MPNet+CE@50: 2; word overlap 0.80*

**Query:** What is the best laptop to buy in and around 70000 rupees?

- Relevant (rank 4 in MPNet+CE@50): Which is the best laptop under 70000 Rupees?
- Top 3 retrieved by MPNet+CE@50:
  1. Which is best Laptop to buy in around 60000 Rupees, with best configuration?
  2. Which is the best laptop to buy around 70k INR (rupees)?
  3. Which is the best laptop to buy in a range of 700$, 800$ or around that?

*MPNet first relevant rank: 1; MPNet+CE@50: 4; word overlap 0.43*

