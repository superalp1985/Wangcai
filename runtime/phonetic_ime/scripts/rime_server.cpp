#include <cstring>
#include <iostream>
#include <string>

#include "rime_api.h"

static void init_traits(RimeTraits& traits) {
  std::memset(&traits, 0, sizeof(traits));
  traits.data_size = sizeof(RimeTraits) - sizeof(traits.data_size);
}

static void init_context(RimeContext& ctx) {
  std::memset(&ctx, 0, sizeof(ctx));
  ctx.data_size = sizeof(RimeContext) - sizeof(ctx.data_size);
}

static bool feed(RimeApi* api, RimeSessionId session, const std::string& input) {
  api->clear_composition(session);
  for (unsigned char ch : input) {
    api->process_key(session, static_cast<int>(ch), 0);
  }
  return true;
}

static std::string top1(RimeApi* api, RimeSessionId session) {
  RimeContext ctx;
  init_context(ctx);
  if (!api->get_context(session, &ctx)) {
    return "";
  }
  std::string result;
  if (ctx.menu.num_candidates > 0 && ctx.menu.candidates && ctx.menu.candidates[0].text) {
    result = ctx.menu.candidates[0].text;
  }
  api->free_context(&ctx);
  return result;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: rime_server.exe <user_dir> <shared_dir> <staging_dir> <schema>\n";
    return 2;
  }
  const char* user_dir = argv[1];
  const char* shared_dir = argv[2];
  const char* staging_dir = argv[3];
  const char* schema_id = argv[4];

  RimeApi* api = rime_get_api();
  if (!api) {
    std::cerr << "rime_get_api failed\n";
    return 1;
  }

  RimeTraits traits;
  init_traits(traits);
  traits.shared_data_dir = shared_dir;
  traits.user_data_dir = user_dir;
  traits.staging_dir = staging_dir;
  traits.app_name = "rime.wangcai_phonetic_server";
  traits.distribution_name = "Wangcai Phonetic Server";
  traits.distribution_code_name = "wangcai_phonetic_server";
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

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "__quit__") {
      break;
    }
    feed(api, session, line);
    std::cout << top1(api, session) << std::endl;
  }

  api->destroy_session(session);
  api->finalize();
  return 0;
}
