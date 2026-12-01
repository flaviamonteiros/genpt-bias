# Procedimento para operar pods (RunPod) — GenPT-Bias

Escrito em 28/10/2026 a pedido da autora, a partir dos erros reais de 18, 24, 26
e 28/10. Seguir na ordem, todas as vezes. Cada item diz de qual erro veio.

## Antes de ligar
1. **A autora está na máquina** e aprovou a rodada (regra de 20/10).
2. **Saldo e pods**: consultar saldo (GraphQL `myself.clientBalance`) e listar
   pods. Nenhum pod deve estar ligado sem uso.
3. **Estimativa de custo com base medida**, não por analogia solta: tempo de
   uma rodada parecida no mesmo tipo de máquina × US$/h. Dizer a faixa e o que
   pode mudá-la. (28/10: estimei o R2 por analogia ao f41 e errei para mais.)
4. **Onde roda cada parte**: tudo que for cálculo pesado precisa rodar na GPU,
   inclusive otimizações "auxiliares" (28/10: o jogo do RLACE ficou na CPU
   compartilhada do pod, a GPU parada a 0% por 80 min, ~US$ 0,90 perdidos).
   Testar a velocidade de 1 passo no pod antes de soltar a rodada inteira.
5. **Paralelismo**: processos em paralelo no mesmo pod precisam limitar threads
   (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`) e dividir a GPU de forma conhecida.

## Ao criar o pod
6. Sem disco permanente quando não precisa (`volumeInGb: 0`): parado, não cobra.
7. Conferir o status **logo depois** de criar e de novo ao fim do turno (18/10:
   pod ficou 10 h ligado à toa).
8. Se `start` de pod antigo falhar ("not enough free GPUs"), criar um novo; não
   insistir no antigo.

## Ambiente do pod
9. **Mesmas versões do Mac** (transformers 5.20.0, torch 2.14.1, sae-lens
   6.54.5). Imagem antiga traz torchvision incompatível: desinstalar
   (28/10). Versão errada muda a tokenização (24/10: no Tucano, " ele" virou
   2 tokens com transformers 4.51 e o f39 quebrou).
10. **Modelos com acesso controlado** (Gemma): o pod precisa do token do
    Hugging Face antes de rodar (28/10: os dois Gemma falharam com 401).
    Testar `whoami()` no pod.
11. Teste de fumaça no pod: importar tudo, carregar o tokenizador de cada
    modelo e conferir os tokens críticos (" ele"/" ela" = 1 token).

## Ao enviar e iniciar
12. **Conferir que todos os arquivos chegaram** (md5 Mac × pod) antes de
    rodar (26/10: o f43 "terminou" no pod sem existir lá).
13. Cada tarefa registra **código de saída**, não só "fim" (26/10).
14. Iniciar remotamente sempre com `ssh -n` e `nohup … < /dev/null &`; sem
    isso o ssh fica preso esperando a tarefa (28/10).
15. **Nunca usar `pkill -f <padrão>` dentro de `ssh … "…"`**: o padrão casa com
    o próprio comando do ssh, que se mata antes de matar o alvo (28/10: as
    rodadas antigas continuaram vivas e 6 processos rodaram juntos). Matar por
    PID (`pgrep` → conferir → `kill PID`) e conferir depois com `ps`.
16. Ao reiniciar uma tarefa: matar primeiro os "embrulhos" (scripts de fila) e
    só depois os processos, e conferir que nenhum embrulho vai escrever o
    marcador de fim por engano (28/10: `FIM_FILA2` foi escrito pelo embrulho
    antigo).
17. Arquivo de saída novo quando o método muda (ex.: `f40e2_*`), para nunca
    misturar rodadas.

## Durante
18. **Quem desliga é o Mac, pela API REST** (24/10: o desligamento de dentro do
    pod não funcionava). O vigia do Mac: traz os resultados a cada 10 min,
    procura o marcador de fim, desliga e confere `EXITED`.
19. **Limite de tempo do vigia conta a partir do início da tarefa atual**; ao
    reiniciar a tarefa, reiniciar o vigia (28/10: o limite contava desde 16h35
    e cortaria o f40 reiniciado às 18h11).
20. O vigia depende do Mac: **na tomada, tampa aberta, com internet** (26/10:
    tampa fechada = Mac dorme). Avisar a autora se o Mac estiver na bateria.
21. Conferir no meio: GPU em uso (`nvidia-smi`), CPU, processos ativos e o
    log. GPU a 0% por muito tempo = algo errado.

## Depois
22. Resultados no Mac antes de desligar; pod `EXITED` confirmado pela API;
    saldo anotado; registrar no painel e na memória o custo real.
23. Nunca `terminate` sem perguntar (apaga o disco); `stop` basta quando não
    há volume.
24. **Todo `ssh`/`scp` do vigia com tempo limite** (`-o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4`), e conferir o fim com mais frequência perto da hora prevista (29/10: o pod ficou 17 min ligado depois do fim porque o vigia travou numa cópia; parado à mão).
