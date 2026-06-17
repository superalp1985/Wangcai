#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

#include "rime_api.h"

static void init_struct(RimeTraits& traits) {
  std::memset(&traits, 0, sizeof(traits));
  traits.data_size = sizeof(RimeTraits) - sizeof(traits.data_size);
}

static void init_context(RimeContext& ctx) {
  std::memset(&ctx, 0, sizeof(ctx));
  ctx.data_size = sizeof(RimeContext) - sizeof(ctx.data_size);
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: rime_probe.exe <user_dir> <shared_dir> <staging_dir> <input> [schema]\n";
    return 2;
  }
  const char* user_dir = argv[1];
  const char* shared_dir = argv[2];
  const char* staging_dir = argv[3];
  std::string input = argv[4];
  const char* schema_id = argc >= 6 ? argv[5] : "wangcai_master_strict_trained";

  RimeApi* api = rime_get_api();
  if (!api) {
    std::cerr << "rime_get_api failed\n";
    return 1;
  }

  RimeTraits traits;
  init_struct(traits);
  traits.shared_data_dir = shared_dir;
  traits.user_data_dir = user_dir;
  traits.staging_dir = staging_dir;
  traits.app_name = "rime.wangcai_phonetic_probe";
  traits.distribution_name = "Wangcai Phonetic Probe";
  traits.distribution_code_name = "wangcai_phonetic_probe";
  traits.distribution_version = "0.1";
  traits.min_log_level = 2;

  api->setup(&traits);
  api->initialize(&traits);

  RimeSessionId session = api->create_session();
  if (!session) {
    std::cerr << "create_session failed\n";
    api->finalize();
    return 1;
  }
  if (!api->select_schema(session, schema_id)) {
    std::cerr << "select_schema failed: " << schema_id << "\n";
    api->destroy_session(session);
    api->finalize();
    return 1;
  }
  api->set_option(session, "ascii_mode", False);
  for (unsigned char ch : input) {
    if (!api->process_key(session, static_cast<int>(ch), 0)) {
      std::cerr << "process_key ignored: " << static_cast<int>(ch) << " '" << ch << "'\n";
    }
  }

  RimeContext ctx;
  init_context(ctx);
  if (!api->get_context(session, &ctx)) {
    std::cerr << "get_context failed\n";
    api->destroy_session(session);
    api->finalize();
    return 1;
  }

  std::cout << "input=" << input << "\n";
  if (api->get_input) {
    const char* raw = api->get_input(session);
    std::cout << "raw=" << (raw ? raw : "") << "\n";
  }
  if (ctx.composition.preedit) {
    std::cout << "preedit=" << ctx.composition.preedit << "\n";
  }
  std::cout << "candidates=" << ctx.menu.num_candidates << "\n";
  int limit = ctx.menu.num_candidates < 10 ? ctx.menu.num_candidates : 10;
  for (int i = 0; i < limit; ++i) {
    RimeCandidate& c = ctx.menu.candidates[i];
    std::cout << i << "\t" << (c.text ? c.text : "") << "\t" << (c.comment ? c.comment : "") << "\n";
  }

  if (api->candidate_list_begin) {
    RimeCandidateListIterator it;
    std::memset(&it, 0, sizeof(it));
    if (api->candidate_list_begin(session, &it)) {
      std::cout << "iterator_candidates:\n";
      int i = 0;
      do {
        std::cout << i << "\t" << (it.candidate.text ? it.candidate.text : "")
                  << "\t" << (it.candidate.comment ? it.candidate.comment : "") << "\n";
        ++i;
      } while (i < 10 && api->candidate_list_next(&it));
      api->candidate_list_end(&it);
    }
  }

  api->free_context(&ctx);
  api->destroy_session(session);
  api->finalize();
  return 0;
}
