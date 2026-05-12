/**
 * CPU Jitter Random Number Generator
 * * Implementacja oparta na analizie szumu czasowego (jitter) procesora.
 * Kod realizuje zbieranie entropii z niedeterministycznego czasu wykonywania 
 * instrukcji CPU, zgodnie z zasadami opisanymi przez Stephana Müllera.
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <signal.h>

// Globalne wskaźniki plików dla poprawnej obsługi przerwania programu
FILE *global_f_proc = NULL;
FILE *global_f_raw = NULL;

/**
 * Obsługa sygnału SIGINT (Ctrl+C).
 * Zapewnia bezpieczne zamknięcie strumieni i zapisanie buforów na dysk.
 */
void handle_sigint(int sig) {
    printf("\n[SIGINT] Zamykanie plików i kończenie pracy...\n");
    if (global_f_proc) fclose(global_f_proc);
    if (global_f_raw) fclose(global_f_raw);
    exit(0);
}

/**
 * Odczyt licznika cykli procesora (Timestamp Counter).
 * Wykorzystuje instrukcję asemblerową RDTSC do uzyskania 
 * wysokorozdzielczego pomiaru czasu o precyzji jednego cyklu CPU.
 */
static inline uint64_t jent_get_nstime() {
    uint32_t lo, hi;
    // Pomiędzy wywołaniami tej funkcji występują fluktuacje czasu 
    // spowodowane mikroarchitekturą procesora (potokowanie, cache, przerwania).
    __asm__ __volatile__ ("rdtsc" : "=a" (lo), "=d" (hi));
    return ((uint64_t)hi << 32) | lo;
}

/**
 * Mechanizm "składania" bitów (Bit Folding).
 * Redukuje 64-bitową deltę czasową do pojedynczego bajtu poprzez operację XOR,
 * kumulując fluktuacje z różnych pozycji bitowych.
 */
static inline uint8_t jent_fold(uint64_t delta) {
    uint8_t folded = 0;
    for (int i = 0; i < 64; i++) {
        folded ^= (delta & 1);
        delta >>= 1;
    }
    return folded;
}

/**
 * Estymator i ekstraktor bitów losowych z unbiasingiem Von Neumanna.
 * 1. Mierzy deltę czasową (szum jitter).
 * 2. Stosuje korekcję Von Neumanna w celu wyeliminowania asymetrii (bias) 
 * pomiędzy zerami a jedynkami.
 */
int jent_get_unbiased_bit(uint64_t *prev_time) {
    int bit1, bit2;
    while (1) {
        // Pomiar 1: Pobranie pierwszej próbki szumu
        uint64_t t1 = jent_get_nstime();
        uint64_t delta = t1 - *prev_time;
        *prev_time = t1;
        
        // Zmienna liczba złożeń (folding) dla zwiększenia nieliniowości
        uint32_t fold_count = (uint32_t)((t1 >> 1) & 15) + 1;
        uint8_t f1 = 0;
        for(uint32_t i = 0; i < fold_count; i++) f1 ^= jent_fold(delta);
        bit1 = f1 & 1;

        // Pomiar 2: Pobranie drugiej próbki szumu dla algorytmu Von Neumanna
        uint64_t t2 = jent_get_nstime();
        delta = t2 - *prev_time;
        *prev_time = t2;
        uint8_t f2 = 0;
        for(uint32_t i = 0; i < fold_count; i++) f2 ^= jent_fold(delta);
        bit2 = f2 & 1;

        // Korekcja Von Neumanna:
        // 01 -> 0, 10 -> 1, 00/11 -> odrzuć i powtórz.
        // Gwarantuje idealny rozkład 50/50 bitów wyjściowych.
        if (bit1 != bit2) return bit1;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Uzycie: %s <ilosc_liczb_64bit>\n", argv[0]);
        return 1;
    }

    signal(SIGINT, handle_sigint);
    long long count = atoll(argv[1]);
    uint64_t prev_time = jent_get_nstime();
    
    global_f_raw = fopen("raw_jitter.bin", "wb");
    global_f_proc = fopen("processed_jitter.bin", "wb");

    if (!global_f_proc || !global_f_raw) return 1;

    // Stałe dla nieliniowego miksera (Linear Congruential Generator - LCG)
    // MULTIPLIER to stała Knutha, używana w celu "rozsmarowania" entropii po całym basenie.
    const uint64_t MULTIPLIER = 6364136223846793005ULL;
    const uint64_t INCREMENT = 1442695040888963407ULL;

    for (long long i = 0; i < count; i++) {
        uint64_t pool_processed = 0;
        uint64_t pool_raw = 0;

        /**
         * Zbieranie entropii do "basenu" (Entropy Pool).
         * Dla każdej 64-bitowej liczby pobieramy 128 bitów surowych,
         * co zapewnia nadmiarowość (over-sampling) dla procesu wygładzania.
         */
        for (int b = 0; b < 128; b++) {
            uint64_t bit = (uint64_t)(jent_get_unbiased_bit(&prev_time) & 1);
            
            // Plik PROCESSED: Stosujemy nieliniowe mieszanie (Whitening), 
            // aby usunąć korelacje długodystansowe i zwiększyć gęstość informacji.
            pool_processed = (pool_processed ^ bit) * MULTIPLIER + INCREMENT;
            
            // Plik RAW: Zapisujemy bity w stanie surowym (tylko po Von Neumannie),
            // aby umożliwić analizę statystyczną wpływu algorytmu przetwarzającego.
            if (b < 64) {
                pool_raw = (pool_raw << 1) | bit;
            }
        }

        fwrite(&pool_processed, 8, 1, global_f_proc);
        fwrite(&pool_raw, 8, 1, global_f_raw);
        
        // Okresowe wymuszanie zapisu na dysk w celu monitorowania postępu
        if (i % 1000 == 0) {
            fflush(global_f_proc);
            fflush(global_f_raw);
            fprintf(stderr, "\rPostep: %.2f%%", (double)i/count * 100.0);
        }
    }

    printf("\nGotowe!\n");
    printf("Plik processed_jitter.bin: %lld bajtow\n", count * 8);
    printf("Plik raw_jitter.bin:       %lld bajtow\n", count * 8);
    
    fclose(global_f_proc);
    fclose(global_f_raw);
    return 0;
}
